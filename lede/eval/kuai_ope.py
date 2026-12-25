"""The sealed prediction on KuaiRand (PLAN.md 2.3): train five rankers on the ordinary logs, estimate
each one's worth four ways from the held-out ordinary logs, and, after the seal, set the estimates
beside the truth from the randomly exposed log.

`estimate` never touches the random log. What the reveal needs from it is written to the data
directory and its SHA-256 goes into the sealed file, so neither the rankers' orders nor the rows
behind an interval can change after the seal:

- `people.npy`: the held-out people, rows of the user table;
- `positions-<ranker>.npy`: each ranker's place for every video, for each of those people;
- `terms-<scope>.npz`: per-person sums behind every estimate.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from lede.data.kuairand import MAIN_TAB, Kuai, Rows
from lede.eval import policy as pol
from lede.eval.ope import ESTIMATORS, diagnose
from lede.eval.sealed import sha256_of

F64 = NDArray[np.float64]
I32 = NDArray[np.int32]
SCOPES = ("tab1", "all_tabs")
HEADLINE = {"scope": "tab1", "metric": "dcg10"}
RANKERS = ("popularity", "mf", "twotower", "twotower_ipw", "gbdt")
TUNING_DAYS = 2
MF_REG = (5.0, 20.0, 80.0)
GBDT_ROUNDS = (50, 100, 200, 400)
MAX_EPOCHS = 6
CHUNK = 256


class Ranker(Protocol):
    def matrix(self, users: I32) -> NDArray[np.float32]: ...


class Popularity:
    """A video's clicks in the training window; the same order for everybody."""

    def __init__(self, r: Rows, n_items: int) -> None:
        self.clicks = np.bincount(r.item, r.click, minlength=n_items)

    def pairs(self, u: I32, i: I32) -> F64:
        return np.asarray(self.clicks[i], dtype=np.float64)

    def matrix(self, users: I32) -> NDArray[np.float32]:
        return np.tile(self.clicks.astype(np.float32), (len(users), 1))


def auc(y: F64, s: F64) -> float:
    """Area under the ROC curve over all rows at once, ties at half credit."""
    from scipy.stats import rankdata

    pos = y > 0
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((rankdata(s)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def in_scope(r: Rows, scope: str) -> Rows:
    return r.where(r.tab == MAIN_TAB) if scope == "tab1" else r


def train_rankers(
    k: Kuai, seed: int = 0, log: Callable[[str], None] = print
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The five, on tab 1's training rows. Each one's single free setting is the one with the
    highest AUC on the window's last two days; it is then refitted on the whole window."""
    from lede.models import gbdt, mf
    from lede.models import kuai_towers as kt
    from lede.models.kuai_rates import last_days

    r = in_scope(k.train, "tab1")
    late = last_days(r, TUNING_DAYS)
    fit, tune = r.where(~late), r.where(late)
    n_u, n_i = len(k.user_ids), len(k.item_ids)
    out: dict[str, Any] = {"popularity": Popularity(r, n_i)}
    tried: dict[str, dict[str, float]] = {
        "popularity": {"none": auc(tune.click, Popularity(fit, n_i).pairs(tune.user, tune.item))}
    }

    def best(name: str) -> str:
        choice = max(tried[name], key=lambda c: tried[name][c])
        log(f"{name}: {tried[name]} -> {choice}")
        return choice

    def mf_auc(reg: float) -> float:
        f = mf.fit(fit.user, fit.item, fit.click, n_u, n_i, reg=reg, seed=seed)
        return auc(tune.click, f.pairs(tune.user, tune.item))

    with ThreadPoolExecutor(len(MF_REG)) as pool:
        tried["mf"] = dict(zip(map(str, MF_REG), pool.map(mf_auc, MF_REG), strict=True))
    out["mf"] = mf.fit(r.user, r.item, r.click, n_u, n_i, reg=float(best("mf")), seed=seed)

    tried["gbdt"] = {
        str(n): auc(tune.click, gbdt.fit(k, fit, n, seed).pairs(tune.user, tune.item))
        for n in GBDT_ROUNDS
    }
    out["gbdt"] = gbdt.fit(k, r, int(best("gbdt")), seed)

    cfg = kt.KuaiTowerConfig()
    for name in ("twotower", "twotower_ipw"):

        def weight(rows: Rows, weighted: bool = name == "twotower_ipw") -> F64 | None:
            if not weighted:
                return None
            e = pol.exposure(rows.user, rows.item, n_u, n_i)
            return kt.training_weights(e.p(rows.user, rows.item), cfg.weight_cap)

        model = kt.build(k, cfg, seed)
        scores: dict[str, float] = {}

        def after(epoch: int, m: Any = model, s: dict[str, float] = scores) -> None:
            s[str(epoch)] = auc(tune.click, kt.vectors(m, k).pairs(tune.user, tune.item))

        kt.train(model, fit, cfg, MAX_EPOCHS, seed, weight(fit), after)
        tried[name] = scores
        final = kt.build(k, cfg, seed)
        kt.train(final, r, cfg, int(best(name)), seed, weight(r))
        out[name] = kt.vectors(final, k)
    record = {
        "rule": "highest AUC on 20 and 21 April, then refitted on 9 to 21 April, tab 1",
        "tuning_auc": tried,
        "chosen": {n: max(t, key=lambda c, t=t: t[c]) for n, t in tried.items()},  # type: ignore[misc]
        "tower": asdict(cfg),
        "gbdt": gbdt.PARAMS,
        "seed": seed,
    }
    return {n: out[n] for n in RANKERS}, record


def score_catalogue(
    ranker: Ranker, people: I32, n_items: int, q: Any, path: Path
) -> tuple[NDArray[np.int16], dict[str, F64]]:
    """Every video's position for every person, saved to `path`, and for each metric the reward
    model's mean under the ranker's policy for each person."""
    out = np.empty((len(people), n_items), dtype=np.int16)
    pis = {m: pol.policy(m, n_items) for m in pol.METRICS}
    target = {m: np.empty(len(people)) for m in pol.METRICS}

    def chunk(s: int) -> None:
        who = people[s : s + CHUNK]
        p = pol.positions(ranker.matrix(who))
        out[s : s + CHUNK] = p
        rewards = q.matrix(who)
        for m, pi in pis.items():
            target[m][s : s + CHUNK] = (pi[p] * rewards).sum(axis=1)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(chunk, range(0, len(people), CHUNK)))
    np.save(path, out)
    return out, target


def interval(rep: F64) -> dict[str, float]:
    lo, hi = np.quantile(rep, [0.025, 0.975])
    return {"lo": float(lo), "hi": float(hi)}


def resampled(terms: F64, counts: NDArray[np.float32]) -> dict[str, F64]:
    return pol.from_terms(counts.astype(np.float64) @ terms)


def estimate(
    k: Kuai,
    rankers: dict[str, Any],
    reward: Any,
    work: Path,
    n_boot: int = 1000,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Every estimate, from the held-out ordinary rows alone."""
    work.mkdir(parents=True, exist_ok=True)
    n_items = len(k.item_ids)
    people = np.unique(k.held_out.user)
    np.save(work / "people.npy", people)
    files = {"people.npy": sha256_of(work / "people.npy")}
    pos: dict[str, NDArray[np.int16]] = {}
    target: dict[str, dict[str, F64]] = {}
    for name, ranker in rankers.items():
        path = work / f"positions-{name}.npy"
        pos[name], target[name] = score_catalogue(ranker, people, n_items, reward, path)
        files[path.name] = sha256_of(path)
        log(f"{name}: {len(people):,} people by {n_items:,} videos ordered")

    scopes: dict[str, Any] = {}
    for scope in SCOPES:
        r = in_scope(k.held_out, scope)
        here = np.unique(r.user)
        at = np.searchsorted(people, r.user)
        e = pol.exposure(r.user, r.item, len(k.user_ids), n_items)
        p_item = e.p(r.user, r.item)
        clip = float(np.sqrt(len(r)))
        shown = np.bincount(r.item, minlength=n_items) > 0
        counts = pol.resample_counts(len(here), n_boot, seed)
        rows_at = np.searchsorted(people, here)
        kept: dict[str, F64] = {}
        res: dict[str, Any] = {}
        for name in rankers:
            res[name] = {}
            for m in pol.METRICS:
                pi = pol.policy(m, n_items)
                by_user = np.zeros(len(k.user_ids))
                by_user[people] = target[name][m]
                d = pol.logged(
                    r.user,
                    r.click,
                    p_item,
                    pi[pos[name][at, r.item]],
                    reward.q(r.user, r.item),
                    by_user,
                )
                diag = diagnose(d, clip)
                log(f"{scope} {name} {m}: {diag}")
                terms = pol.per_user_terms(d, r.user, here, clip)
                kept[f"{name}-{m}"] = terms
                point = pol.from_terms(terms.sum(axis=0))
                rep = resampled(terms, counts)
                unseen = float(pi[pos[name][rows_at][:, ~shown]].sum(axis=1).mean())
                res[name][m] = {
                    "diagnostic": asdict(diag),
                    "policy_on_videos_never_shown": unseen,
                    "estimates": {
                        x: {"point": float(point[x]), **interval(rep[x])} for x in ESTIMATORS
                    },
                }
        path = work / f"terms-{scope}.npz"
        np.savez(path, people=here, **kept)  # type: ignore[arg-type]
        files[path.name] = sha256_of(path)
        scopes[scope] = {
            "rows": len(r),
            "people": len(here),
            "click_rate": float(r.click.mean()),
            "videos_shown": int(shown.sum()),
            "clip": clip,
            "rankers": res,
        }
    return {
        "dataset": "KuaiRand-Pure, ordinary logs of 22 April to 8 May 2022",
        "headline": HEADLINE,
        "metrics": {
            "top100": "click rate of a video drawn evenly from the ranker's first 100",
            "dcg10": "discount-weighted click rate of the first ten of 100 videos drawn evenly",
        },
        "truth_rule": (
            "on the random log's rows for the same people and tabs, each video taken as shown "
            f"with probability 1/{n_items} given the person: the self-normalised estimate, no "
            "clipping, every person weighted equally"
        ),
        "propensity": "exposure share by video within fifths of people by activity, smoothed by 1,000 rows",
        "bootstrap": {"over": "people", "replicates": n_boot, "seed": seed},
        "scopes": scopes,
        "files": files,
    }


def check_files(sealed: dict[str, Any], work: Path) -> None:
    for name, sha in sealed["files"].items():
        if sha256_of(work / name) != sha:
            raise ValueError(f"{name} is not the file the sealed estimates were made with")


def reveal(k: Kuai, random_rows: Rows, sealed: dict[str, Any], work: Path) -> dict[str, Any]:
    """The truth, each estimator's error and Kendall's tau, over the same resampled people."""
    check_files(sealed, work)
    n_items = len(k.item_ids)
    people = np.load(work / "people.npy")
    names = list(sealed["scopes"][SCOPES[0]]["rankers"])
    n_boot, seed = sealed["bootstrap"]["replicates"], sealed["bootstrap"]["seed"]
    truth_terms: dict[tuple[str, str, str], F64] = {}
    base: dict[str, Any] = {}
    for scope in SCOPES:
        with np.load(work / f"terms-{scope}.npz") as f:
            here = f["people"]
        r = in_scope(random_rows, scope)
        all_rows = len(r)
        r = r.where(np.isin(r.user, here))
        if len(r) == 0:
            raise ValueError(f"the random log has no rows for {scope}")
        shown = np.bincount(r.item, minlength=n_items)
        expected = len(r) / n_items
        base[scope] = {
            "rows": all_rows,
            "rows_of_the_same_people": len(r),
            "people": len(np.unique(r.user)),
            "click_rate": float(r.click.mean()),
            "videos_shown": int((shown > 0).sum()),
            "chi2_per_df_of_even_exposure": float(
                ((shown - expected) ** 2 / expected).sum() / (n_items - 1)
            ),
        }
        for name in names:
            pos = np.load(work / f"positions-{name}.npy", mmap_mode="r")
            place = np.asarray(pos[np.searchsorted(people, r.user), r.item])
            for m in pol.METRICS:
                d = pol.logged(
                    r.user, r.click, np.full(len(r), 1 / n_items), pol.policy(m, n_items)[place]
                )
                truth_terms[scope, name, m] = pol.per_user_terms(d, r.user, here, np.inf)

    out: dict[str, Any] = {}
    for scope in SCOPES:
        with np.load(work / f"terms-{scope}.npz") as f:
            est_terms = {key: f[key] for key in f.files}
        counts = pol.resample_counts(len(est_terms["people"]), n_boot, seed)
        out[scope] = {"random_log": base[scope], "metrics": {}}
        for m in pol.METRICS:
            t_point = np.empty(len(names))
            t_rep = np.empty((len(names), n_boot))
            e_point = {x: np.empty(len(names)) for x in ESTIMATORS}
            e_rep = {x: np.empty((len(names), n_boot)) for x in ESTIMATORS}
            table: dict[str, Any] = {}
            for j, name in enumerate(names):
                tt, et = truth_terms[scope, name, m], est_terms[f"{name}-{m}"]
                t_point[j] = pol.from_terms(tt.sum(axis=0))["snips"]
                t_rep[j] = resampled(tt, counts)["snips"]
                point, rep = pol.from_terms(et.sum(axis=0)), resampled(et, counts)
                table[name] = {
                    "truth": {"point": float(t_point[j]), **interval(t_rep[j])},
                    "error": {},
                }
                for x in ESTIMATORS:
                    e_point[x][j], e_rep[x][j] = point[x], rep[x]
                    table[name]["error"][x] = {
                        "point": float(point[x] - t_point[j]),
                        **interval(rep[x] - t_rep[j]),
                    }
            summary = {}
            for x in ESTIMATORS:
                taus = np.array([pol.kendall(e_rep[x][:, b], t_rep[:, b]) for b in range(n_boot)])
                mae = np.abs(e_rep[x] - t_rep).mean(axis=0)
                summary[x] = {
                    "kendall_tau": {"point": pol.kendall(e_point[x], t_point), **interval(taus)},
                    "mean_absolute_error": {
                        "point": float(np.abs(e_point[x] - t_point).mean()),
                        **interval(mae),
                    },
                    "picks_the_best_ranker": bool(e_point[x].argmax() == t_point.argmax()),
                }
            out[scope]["metrics"][m] = {"rankers": table, "estimators": summary}
    return {"headline": sealed["headline"], "scopes": out}


def explain(
    k: Kuai, random_rows: Rows, work: Path, names: tuple[str, ...] = RANKERS, least: int = 50
) -> dict[str, Any]:
    """After the reveal, and labelled so: the same videos' click rates when the platform chose who saw
    them and when chance did, and whether the truth depends on taking random exposure as even."""
    n_items = len(k.item_ids)
    o, r = in_scope(k.held_out, "tab1"), in_scope(random_rows, "tab1")

    def by_video(x: Rows) -> tuple[F64, F64]:
        n = np.bincount(x.item, minlength=n_items).astype(np.float64)
        clicks = np.bincount(x.item, x.click, minlength=n_items)
        return n, np.divide(clicks, n, out=np.zeros(n_items), where=n > 0)

    n_o, rate_o = by_video(o)
    n_r, rate_r = by_video(r)
    both = (n_o >= least) & (n_r >= least)
    from scipy.stats import spearmanr

    people = np.load(work / "people.npy")
    with np.load(work / "terms-tab1.npz") as f:
        here = f["people"]
    r = r.where(np.isin(r.user, here))
    share = np.bincount(r.item, minlength=n_items) / len(r)
    truths: dict[str, dict[str, float]] = {}
    for name in names:
        pos = np.load(work / f"positions-{name}.npy", mmap_mode="r")
        pi = pol.policy("dcg10", n_items)[np.asarray(pos[np.searchsorted(people, r.user), r.item])]
        truths[name] = {}
        for label, p in (("even", np.full(len(r), 1 / n_items)), ("observed", share[r.item])):
            d = pol.logged(r.user, r.click, p, pi)
            sums = pol.per_user_terms(d, r.user, here, np.inf).sum(axis=0)
            truths[name][label] = float(pol.from_terms(sums)["snips"])
    return {
        "status": "made after the reveal; it explains the errors and was not predicted",
        "same_videos_tab1": {
            "videos": int(both.sum()),
            "at_least_rows_in_each_log": least,
            "mean_click_rate_when_the_platform_chose": float(rate_o[both].mean()),
            "mean_click_rate_when_chance_chose": float(rate_r[both].mean()),
            "rank_correlation": float(spearmanr(rate_o[both], rate_r[both])[0]),
        },
        "truth_dcg10_tab1_by_exposure_assumption": truths,
    }
