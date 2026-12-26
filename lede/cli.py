"""The `lede` command line. Commands are added as the weeks build them (PLAN.md section 4)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import typer

from lede.paths import data_dir, repo_root

if TYPE_CHECKING:
    import pandas as pd

app = typer.Typer(no_args_is_help=True, add_completion=False)
data_app = typer.Typer(no_args_is_help=True, help="Fetch, verify and split the datasets.")
ope_app = typer.Typer(no_args_is_help=True, help="Off-policy estimates and the seal.")
ops_app = typer.Typer(no_args_is_help=True, help="Rented-machine guards.")
rank_app = typer.Typer(no_args_is_help=True, help="Rankers on MIND.")
eval_app = typer.Typer(no_args_is_help=True, help="The evaluator and its checks.")
features_app = typer.Typer(no_args_is_help=True, help="The feature pipeline (pipeline.sql).")
train_app = typer.Typer(no_args_is_help=True, help="The learned rankers, on the rented GPU.")
text_app = typer.Typer(no_args_is_help=True, help="The frozen sentence encoder.")
index_app = typer.Typer(no_args_is_help=True, help="The index benchmark.")
rerank_app = typer.Typer(no_args_is_help=True, help="The diversity re-ranker.")
app.add_typer(data_app, name="data")
app.add_typer(index_app, name="index")
sim_app = typer.Typer(no_args_is_help=True, help="The reader simulator and the feedback loop.")
app.add_typer(sim_app, name="sim")
app.add_typer(ope_app, name="ope")
app.add_typer(ops_app, name="ops")
app.add_typer(rank_app, name="rank")
app.add_typer(eval_app, name="eval")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")
app.add_typer(text_app, name="text")
app.add_typer(rerank_app, name="rerank")
site_app = typer.Typer(no_args_is_help=True, help="The static site.")
app.add_typer(site_app, name="site")

TF_PACKAGES = ("tensorflow", "keras", "numpy", "faiss-cpu")
OPE_PACKAGES = ("tensorflow", "keras", "xgboost", "numpy", "scipy")
SIM_PACKAGES = ("tensorflow", "keras", "xgboost", "scikit-learn", "numba", "numpy")
INDEX_PACKAGES = ("faiss-cpu", "numba", "numpy", "h5py")
TORCH_PACKAGES = ("torch", "transformers", "tokenizers", "numpy")


def _results(name: str) -> Path:
    return repo_root() / "manifests" / "results" / name


MANIFEST = Path("manifests") / "checksums.json"


@data_app.command("fetch")
def data_fetch(names: list[str] = typer.Argument(..., help="Sources, or 'all'.")) -> None:
    """Download, verify and unpack. Run on the rented machine."""
    from lede.data.fetch import SOURCES, fetch

    chosen = list(SOURCES) if names == ["all"] else names
    unknown = [n for n in chosen if n not in SOURCES]
    if unknown:
        raise typer.BadParameter(f"unknown sources {unknown}; known: {sorted(SOURCES)}")
    for name in chosen:
        rec = fetch(name, data_dir(), repo_root() / MANIFEST)
        typer.echo(f"{name}: {rec.bytes} bytes, sha256 {rec.sha256}")


@data_app.command("split")
def data_split(size: str = typer.Option("large", help="large or small")) -> None:
    """MIND's fit, tune and test splits, with the leakage checks; summary to manifests/."""
    from lede.data.mind import read_behaviors
    from lede.data.splits import split_mind

    root = data_dir() / "mind"
    s = split_mind(
        read_behaviors(root / f"{size}-train" / "behaviors.tsv"),
        read_behaviors(root / f"{size}-dev" / "behaviors.tsv"),
    )
    out = data_dir() / "splits" / f"mind-{size}"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("fit", s.fit), ("tune", s.tune), ("test", s.test)):
        df.to_parquet(out / f"{name}.parquet", index=False)
    summary = repo_root() / "manifests" / f"splits-mind-{size}.json"
    summary.write_text(json.dumps(s.summary(), indent=2) + "\n", encoding="utf-8", newline="\n")
    typer.echo(json.dumps(s.summary(), indent=2))


@data_app.command("counts")
def data_counts() -> None:
    """Count every fetched dataset, check the published figures, write manifests/counts.json.

    Opens KuaiRand's ordinary logs only; the random-exposure log is not read here."""
    import pandas as pd

    from lede.data.counts import behaviours_summary, kuairand_summary, mind_checks
    from lede.data.mind import read_behaviors, read_news

    root = data_dir()
    out: dict[str, object] = {}
    checks = []
    for size, splits in (("small", ("train", "dev")), ("large", ("train", "dev", "test"))):
        behaviours, news = [], []
        for split in splits:
            d = root / "mind" / f"{size}-{split}"
            b = read_behaviors(d / "behaviors.tsv")
            n = read_news(d / "news.tsv")
            out[f"mind-{size}-{split}"] = {**behaviours_summary(b), "news_rows": len(n)}
            behaviours.append(b)
            news.append(n)
        checks += mind_checks(behaviours, news, small=size == "small", splits=splits)
    pure = root / "kuairand" / "pure"
    logs = [
        pd.read_csv(pure / f"log_standard_{span}_pure.csv")
        for span in ("4_08_to_4_21", "4_22_to_5_08")
    ]
    summary, kchecks = kuairand_summary(
        logs,
        user_feature_rows=len(pd.read_csv(pure / "user_features_pure.csv")),
        video_feature_rows=len(pd.read_csv(pure / "video_features_basic_pure.csv")),
    )
    out["kuairand-pure-ordinary"] = summary
    checks += kchecks
    out["checks"] = [
        {
            "name": c.name,
            "measured": c.measured,
            "published": c.published,
            "source": c.source,
            "binding": c.binding,
            "ok": c.ok,
        }
        for c in checks
    ]
    path = repo_root() / "manifests" / "counts.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    for c in checks:
        mark = "ok  " if c.ok else ("FAIL" if c.binding else "diff")
        typer.echo(f"{mark} {c.name}: {c.measured:,} (published {c.published:,})")
    if not all(c.ok for c in checks if c.binding):
        raise typer.Exit(1)


@data_app.command("random")
def data_random() -> None:
    """Open KuaiRand's randomly exposed log. Refuses unless the seal holds."""
    from lede.data.random import load_random_exposure

    frame, seal = load_random_exposure(data_dir(), repo_root())
    typer.echo(f"seal {seal.sha256[:12]} committed {seal.committed_at} in {seal.commit[:12]}")
    typer.echo(f"random-exposure log: {len(frame)} rows")


def _mind(size: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    import pandas as pd

    from lede.data.mind import read_behaviors, read_news

    root = data_dir() / "mind"
    train = read_behaviors(root / f"{size}-train" / "behaviors.tsv")
    dev = read_behaviors(root / f"{size}-dev" / "behaviors.tsv")
    news = pd.concat(
        [read_news(root / f"{size}-{s}" / "news.tsv") for s in ("train", "dev")]
    ).drop_duplicates("news_id")
    return train, dev, news.set_index("news_id")["category"]


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


@rank_app.command("baselines")
def rank_baselines(size: str = typer.Option("large"), n_boot: int = 1000) -> None:
    """Tune the three baselines on the tuning day, score the validation day, write results."""
    import pandas as pd

    from lede.models.run_baselines import run, summarise

    train, dev, category = _mind(size)
    r = run(train, dev, category)
    out = data_dir() / "runs" / f"baselines-mind-{size}"
    out.mkdir(parents=True, exist_ok=True)
    for name, s in r.test.items():
        pd.DataFrame(
            {
                "impression_id": r.candidates.rows["impression_id"].to_numpy(),
                "news_id": r.candidates.rows["news_id"].to_numpy(),
                "score": s.scores,
            }
        ).to_parquet(out / f"{name}.parquet", index=False)
    summary = summarise(r, n_boot=n_boot)
    summary["dataset"] = f"mind-{size}, validation day"
    _write_json(repo_root() / "manifests" / "results" / f"baselines-mind-{size}.json", summary)
    for name, e in summary["rankers"].items():
        cells = "  ".join(
            f"{m} {e[m]['point']:.4f} [{e[m]['low']:.4f}, {e[m]['high']:.4f}]"
            for m in ("auc", "mrr", "ndcg@5", "ndcg@10")
        )
        typer.echo(f"{name:<11} {cells}")
    typer.echo(f"choices: {summary['choices']}")


@rank_app.command("external")
def rank_external(
    name: str = typer.Option(..., help="The ranker's name in the results file, such as nrms"),
    scores: Path = typer.Option(..., help="Parquet of impression_id, position, score"),
    size: str = typer.Option("large"),
    n_boot: int = 1000,
    run_record: Path | None = typer.Option(None, help="The run's own JSON, kept beside"),
) -> None:
    """Score a ranker made outside this package on the validation day, with intervals."""
    import pandas as pd

    from lede.data.mind import read_behaviors, read_news
    from lede.eval.metrics import evaluate
    from lede.models.baselines import candidates
    from lede.models.external import line_up
    from lede.models.run_baselines import _interval, tied_fraction

    root = data_dir() / "mind"
    dev = read_behaviors(root / f"{size}-dev" / "behaviors.tsv")
    news = pd.concat(
        [read_news(root / f"{size}-{s}" / "news.tsv") for s in ("train", "dev")]
    ).drop_duplicates("news_id")
    s = line_up(candidates(dev, news.set_index("news_id")["category"]), pd.read_parquet(scores))
    metrics, skipped = evaluate(s, n_boot=n_boot)
    out: dict[str, object] = {
        "dataset": f"mind-{size}, validation day",
        "ranker": name,
        **{m: _interval(v) for m, v in metrics.items()},
        "skipped_impressions": skipped,
        "tied_candidates_fraction": tied_fraction(s),
    }
    if run_record is not None:
        out["run"] = json.loads(run_record.read_text(encoding="utf-8"))
    _write_json(repo_root() / "manifests" / "results" / f"{name}-mind-{size}.json", out)
    for m, v in metrics.items():
        typer.echo(f"{m:<8} {v.point:.4f} [{v.low:.4f}, {v.high:.4f}]")


@eval_app.command("parity")
def eval_parity(size: str = typer.Option("small")) -> None:
    """The evaluator against MIND's official scorer, on each baseline's validation-day scores."""
    from lede.eval.parity import compare, official_script
    from lede.models.run_baselines import run

    train, dev, category = _mind(size)
    r = run(train, dev, category)
    script = official_script(data_dir() / "ref" / "evaluate.py")
    results = {}
    for name, s in r.test.items():
        results[name] = compare(s, script, data_dir() / "parity" / f"mind-{size}-{name}")
        d = results[name]["absolute_difference"]
        typer.echo(f"{name}: agree, largest difference {max(d.values()):.2e}")  # type: ignore[attr-defined]
    _write_json(repo_root() / "manifests" / "results" / f"parity-mind-{size}.json", results)


def _features(size: str, engine: str, half_life_h: float) -> dict[str, object]:
    """Stage MIND's train and dev files, run pipeline.sql in `engine` with the validation day's
    start as the cutoff, and return the tables' digests."""
    from lede.features import duck
    from lede.features.parity import digests
    from lede.features.sql import Params
    from lede.features.stage import epoch_seconds, stage

    train, dev, category = _mind(size)
    root = data_dir() / "features" / f"mind-{size}"
    inputs = stage({"train": train, "dev": dev}, category, root / "input")
    cutoff = int(epoch_seconds(dev["time"]).min())
    params = Params(cutoff=cutoff, half_life_h=half_life_h)
    if engine == "duckdb":
        duck.run(inputs, params, root / engine)
    elif engine == "spark":
        from lede.features import spark

        spark.run(inputs, params, root / engine)
    else:
        raise typer.BadParameter("duckdb or spark", param_hint="--engine")
    return {"cutoff": cutoff, "half_life_h": half_life_h, "tables": digests(root / engine)}


@features_app.command("run")
def features_run(
    engine: str = typer.Option("duckdb", help="duckdb or spark"),
    size: str = typer.Option("large"),
    half_life_h: float = typer.Option(24.0, help="for the time-decayed popularity"),
) -> None:
    """Run pipeline.sql on MIND and record each table's rows and digest."""
    out = _features(size, engine, half_life_h)
    _write_json(repo_root() / "manifests" / "results" / f"features-mind-{size}-{engine}.json", out)
    for name, d in out["tables"].items():  # type: ignore[attr-defined]
        typer.echo(f"{name:<22} {d['rows']:>12,} rows  digest {d['hash']}")


@features_app.command("parity")
def features_parity(size: str = typer.Option("small"), half_life_h: float = 24.0) -> None:
    """Run pipeline.sql in DuckDB and in Spark and require the same tables."""
    from lede.features.parity import compare

    a = _features(size, "duckdb", half_life_h)
    b = _features(size, "spark", half_life_h)
    same = compare(a["tables"], b["tables"])  # type: ignore[arg-type]
    _write_json(
        repo_root() / "manifests" / "results" / f"features-parity-mind-{size}.json",
        {"duckdb": a, "spark": b, "same": same},
    )
    for name, ok in same.items():
        typer.echo(f"{name:<22} {'same' if ok else 'DIFFERENT'}")
    if not all(same.values()):
        raise typer.Exit(1)


@features_app.command("bench")
def features_bench(
    times: int = typer.Option(..., help="how many times MIND-large"),
    repeats: int = typer.Option(3, help="runs of each engine, taking turns"),
) -> None:
    """Time DuckDB and Spark on the pipeline; run nothing else on the machine."""
    from lede.features.bench import bench
    from lede.features.sql import Params
    from lede.features.stage import epoch_seconds, stage
    from lede.models.prepare import environment

    train, dev, category = _mind("large")
    work = data_dir() / "features" / "bench"
    inputs = stage({"train": train, "dev": dev}, category, work / "input")
    params = Params(cutoff=int(epoch_seconds(dev["time"]).min()), half_life_h=24.0)
    del train, dev
    out = bench(inputs, params, times, repeats, work)
    out["environment"] = environment(("duckdb", "pyspark"))
    _write_json(_results(f"engines-mind-large-{times}x.json"), out)
    for engine, runs in out["runs"].items():
        for r in runs:
            typer.echo(f"{times}x {engine:<7} {r['seconds']:7.1f} s  peak {r['peak_mb']:8,.0f} MB")
    typer.echo(f"same tables: {out['same_tables']}")
    if not all(out["same_tables"].values()):
        raise typer.Exit(1)


@ope_app.command("estimate")
def ope_estimate(n_boot: int = 1000) -> None:
    """Train KuaiRand's five rankers and write sealed/estimates.json from the ordinary logs."""
    from lede.data.kuairand import load
    from lede.eval import kuai_ope as ko
    from lede.eval.sealed import ESTIMATES_FILE, SEALED_FILE
    from lede.models.kuai_rates import reward_model
    from lede.models.prepare import environment

    if (repo_root() / SEALED_FILE).exists():
        raise typer.BadParameter("the estimates are sealed; they are made once")
    k = load(data_dir())
    rankers, training = ko.train_rankers(k, log=typer.echo)
    reward = reward_model(k, ko.in_scope(k.train, "tab1"))
    out = ko.estimate(k, rankers, reward, data_dir() / "work" / "kuairand", n_boot, log=typer.echo)
    out["training"] = training
    out["reward_model"] = {
        "form": "logistic on the person's, the video's and the tag's smoothed click rates",
        "coefficients": [float(b) for b in reward.beta],
    }
    out["environment"] = environment(OPE_PACKAGES)
    _write_json(repo_root() / ESTIMATES_FILE, out)


@ope_app.command("reveal")
def ope_reveal() -> None:
    """Open the random log under the seal; write the truth and each estimator's error."""
    from lede.data.kuairand import load, rows
    from lede.data.random import load_random_exposure
    from lede.eval import kuai_ope as ko
    from lede.eval.sealed import ESTIMATES_FILE

    frame, seal = load_random_exposure(data_dir(), repo_root())
    sealed = json.loads((repo_root() / ESTIMATES_FILE).read_text(encoding="utf-8"))
    k = load(data_dir())
    shown = rows(frame, k.user_ids, k.item_ids)
    out = ko.reveal(k, shown, sealed, data_dir() / "work" / "kuairand")
    out["seal"] = {"sha256": seal.sha256, "commit": seal.commit, "committed_at": seal.committed_at}
    _write_json(_results("sealed-kuairand.json"), out)
    head = out["scopes"][ko.HEADLINE["scope"]]["metrics"][ko.HEADLINE["metric"]]
    for name, e in head["estimators"].items():
        tau, mae = e["kendall_tau"]["point"], e["mean_absolute_error"]["point"]
        typer.echo(f"{name:<6} tau {tau:+.2f} mean absolute error {mae:.4f}")


@ope_app.command("explain")
def ope_explain() -> None:
    """After the reveal: the same videos under the platform's choice and under chance."""
    from lede.data.kuairand import load, rows
    from lede.data.random import load_random_exposure
    from lede.eval import kuai_ope as ko

    frame, _ = load_random_exposure(data_dir(), repo_root())
    k = load(data_dir())
    out = ko.explain(k, rows(frame, k.user_ids, k.item_ids), data_dir() / "work" / "kuairand")
    _write_json(_results("sealed-kuairand-explained.json"), out)
    typer.echo(json.dumps(out["same_videos_tab1"], indent=2))


@ope_app.command("seal")
def ope_seal() -> None:
    """Write sealed/SEALED for sealed/estimates.json. Commit that file alone, then reveal."""
    from lede.eval.sealed import SEALED_FILE, write_seal

    path = write_seal(repo_root())
    typer.echo(f"wrote {path}; now: git add {SEALED_FILE} && git commit (the estimates stay out)")


@ope_app.command("check")
def ope_check() -> None:
    """Check the seal without opening anything."""
    from lede.eval.sealed import check_sealed

    seal = check_sealed(repo_root())
    typer.echo(f"seal holds: {seal.sha256} committed {seal.committed_at} ({seal.commit})")


@ops_app.command("watchdog")
def ops_watchdog(
    self_id: str | None = typer.Option(None, "--self", help="Watch only this pod."),
    idle_minutes: float = 30.0,
    max_hours: float = 8.0,
) -> None:
    """Delete this project's idle or overlong RunPod pods."""
    from lede.ops.watchdog import Policy, RunPod, key_from_env, watch

    watch(
        RunPod(key_from_env()),
        Policy(idle_minutes=idle_minutes, max_hours=max_hours),
        self_id=self_id,
        clock=time.time,
    )


@ops_app.command("pod-up")
def ops_pod_up(
    name: str = typer.Option(..., help="Must start with lede- (the watchdog's prefix)"),
    gpu: str = typer.Option("NVIDIA RTX A5000", help="A RunPod gpuTypes id"),
    cloud: str = "COMMUNITY",
    public_key_file: Path = typer.Option(
        Path.home() / ".ssh" / "runpod_smallprint.pub", help="The key the pod lets in"
    ),
    min_memory_gb: int = typer.Option(48, help="The host's memory floor"),
    hf_secret: str = typer.Option("", help="A RunPod secret holding the Hugging Face token"),
) -> None:
    """Rent one pod with a public IP, wait for its SSH port, print id, host, port and price."""
    from lede import env
    from lede.ops.pod import Pods, PodSpec
    from lede.ops.watchdog import key_from_env

    env.load()
    pods = Pods(key_from_env())
    key = public_key_file.read_text(encoding="utf-8") if public_key_file.is_file() else ""
    pod_id, cost = pods.deploy(
        PodSpec(
            name,
            gpu,
            cloud=cloud,
            public_key=key,
            min_memory_gb=min_memory_gb,
            secrets=(("HF_TOKEN", hf_secret),) if hf_secret else (),
        )
    )
    try:
        ssh = pods.wait_ssh(pod_id)
    except BaseException:
        pods.delete(pod_id)  # a pod that never came up is not left running
        raise
    typer.echo(json.dumps({"id": pod_id, "host": ssh.host, "port": ssh.port, "cost_per_hr": cost}))


@ops_app.command("pod-status")
def ops_pod_status(pod_id: str = typer.Argument(..., help="The pod to ask RunPod about")) -> None:
    """GONE, or the pod's status, uptime and GPU use, as RunPod's API reports them."""
    from lede import env
    from lede.ops.pod import Pods
    from lede.ops.watchdog import key_from_env

    env.load()
    typer.echo(Pods(key_from_env()).status(pod_id))


@ops_app.command("pod-down")
def ops_pod_down(
    pod_id: str = typer.Argument("", help="The pod to terminate"),
    name: str = typer.Option("", help="Instead: terminate every pod with this exact name"),
) -> None:
    """Terminate a pod, or every pod with a name (the launcher's sweep on every exit)."""
    from lede import env
    from lede.ops.watchdog import PREFIX, RunPod, key_from_env

    env.load()
    api = RunPod(key_from_env())
    if name:
        if not name.startswith(PREFIX):
            raise typer.BadParameter(f"only this project's pods ({PREFIX}...) are swept")
        ids = [s.pod_id for s in api.pods(0.0, include_starting=True) if s.name == name]
    else:
        ids = [pod_id] if pod_id else []
    for i in ids:
        api.delete(i)
        typer.echo(f"terminated {i}")


@ops_app.command("idle-guard")
def ops_idle_guard(
    idle_minutes: float = 30.0,
    max_hours: float = 12.0,
    busy_pct: float | None = typer.Option(
        None, help="Idle at or under this whole-machine CPU percentage; default half a core."
    ),
) -> None:
    """Power this machine off when idle or past its lifetime. Run on the rented machine."""
    from lede.ops.idle import IdlePolicy, guard, half_a_core_pct

    threshold = busy_pct if busy_pct is not None else half_a_core_pct()
    print(f"idle guard: {idle_minutes} min at or under {threshold:.2f}% CPU, {max_hours} h cap")
    guard(IdlePolicy(idle_minutes=idle_minutes, busy_idle_pct=threshold, max_hours=max_hours))


@text_app.command("embed")
def text_embed(size: str = typer.Option("large")) -> None:
    """Sentence vectors for every story (the text environment)."""
    from lede.models.prepare import environment, load_mind
    from lede.models.run_textenc import run

    rec = run(load_mind(size))
    rec["environment"] = environment(TORCH_PACKAGES)
    _write_json(_results(f"textenc-mind-{size}.json"), rec)
    typer.echo(f"text vectors: {rec['stories']} stories in {rec['seconds']:.0f} s")


@train_app.command("twotower")
def train_twotower(
    size: str = typer.Option("large"),
    stage: str = typer.Option(
        ..., help="tune (choose on the tuning day), final, recall or readers"
    ),
) -> None:
    """The two-tower: tune writes the choice, final reads it and scores the validation day.
    Recall compares the configurations over the tuning day's pool, after the fact. Readers
    writes the index benchmark's queries from the saved weights."""
    from lede.models import run_twotower as rt
    from lede.models.prepare import environment, load_mind, load_text_vectors

    m = load_mind(size)
    text = load_text_vectors(size, m.stories)
    tuning_path = _results(f"twotower-tuning-mind-{size}.json")
    if stage == "tune":
        rec = rt.tune(m, text, log=typer.echo)
        rec["environment"] = environment(TF_PACKAGES)
        _write_json(tuning_path, rec)
        typer.echo(f"chosen: {rec['chosen']}")
    elif stage == "final":
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
        rec = rt.final(m, text, tuning, _results(""), log=typer.echo)
        rec["environment"] = environment(TF_PACKAGES)
        _write_json(_results(f"twotower-run-mind-{size}.json"), rec)
    elif stage == "recall":
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
        rec = rt.tuning_recall(m, text, tuning, log=typer.echo)
        rec["environment"] = environment(TF_PACKAGES)
        _write_json(_results(f"twotower-tuning-recall-mind-{size}.json"), rec)
    elif stage == "readers":
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
        typer.echo(f"reader vectors: {rt.reader_vectors(m, text, tuning):,}")
    else:
        raise typer.BadParameter("stage is tune, final, recall or readers")


@train_app.command("crossenc")
def train_crossenc(
    size: str = typer.Option("large"),
    train_groups: int = typer.Option(1_000_000, help="Clicks sampled to train on (smoke: fewer)"),
) -> None:
    """The re-ranker: fine-tune on the training week, score the validation day (the text
    environment)."""
    from lede.models.crossenc import CrossConfig
    from lede.models.prepare import environment, load_mind
    from lede.models.run_crossenc import run

    rec = run(load_mind(size), CrossConfig(train_groups=train_groups), log=typer.echo)
    rec["environment"] = environment(TORCH_PACKAGES)
    _write_json(_results(f"crossenc-run-mind-{size}.json"), rec)


@index_app.command("bench")
def index_bench(
    kind: str = typer.Argument(
        ..., help="scratch, faiss-hnsw-1, faiss-hnsw-all, faiss-ivfpq, faiss-flat"
    ),
    limit: int = typer.Option(0, help="Only the first vectors, for a trial; exact answers remade"),
    dataset: str = typer.Option(
        "glove", help="glove, or mind: the two-tower's stories and readers"
    ),
) -> None:
    """One index on one dataset, alone in this process; run nothing else on the machine."""
    from lede.index import bench
    from lede.index.hnsw import exact
    from lede.models.prepare import environment

    if dataset == "glove":
        x, q, truth = bench.load_glove(data_dir() / "raw" / "glove-100-angular.hdf5")
        source = "glove-100-angular"
    elif dataset == "mind":
        x, q, truth = bench.load_mind_stories(data_dir() / "work" / "mind-large" / "twotower")
        source = "MIND-large stories and validation-day readers, two-tower seed 0"
    else:
        raise typer.BadParameter("dataset is glove or mind")
    if limit:
        x, q = x[:limit], q[:1000]
        truth = exact(x, q, bench.K)
    out = bench.run(kind, x, q, truth)
    out["dataset"] = source
    out["environment"] = environment(INDEX_PACKAGES)
    name = f"index-{dataset}-{kind}{'-trial' if limit else ''}.json"
    _write_json(data_dir() / "runs" / name if limit else _results(name), out)
    typer.echo(f"{kind}: built in {out['build_seconds']:.1f} s, {out['index_mb']:.0f} MB")
    for p in out["points"]:
        width = p.get("ef", p.get("probes", 0))
        typer.echo(f"  {width:>4} recall {p['recall@10']:.4f} p50 {p['p50_ms']:.3f} ms")


@rerank_app.command("sweep")
def rerank_sweep(size: str = typer.Option("large"), n_boot: int = 1000) -> None:
    """The price of variety: MMR over the re-ranker's scores at eleven weights."""
    import numpy as np
    import pandas as pd

    from lede.models.prepare import load_mind, load_text_vectors, scored, work_dir
    from lede.models.stories import candidate_rows
    from lede.rerank.sweep import sweep

    m = load_mind(size)
    vectors = load_text_vectors(size, m.stories)
    rows = candidate_rows(m.dev, m.stories, m.histories)
    s = pd.read_parquet(work_dir(size) / "crossenc" / "scores.parquet")
    key = ["impression_id", "position"]
    merged = rows[key].merge(s, on=key, how="left", validate="1:1")
    if merged["score"].isna().any() or len(s) != len(rows):
        raise typer.BadParameter("the re-ranker's scores do not cover the validation day")
    frame = scored(rows, merged["score"].to_numpy(np.float64))
    out = sweep(frame, rows["story"].to_numpy(np.int64), vectors, m.stories.category, n_boot=n_boot)
    out["dataset"] = f"mind-{size}, validation day"
    _write_json(_results(f"variety-mind-{size}.json"), out)
    for p in out["points"]:
        typer.echo(
            f"weight {p['weight']}: ndcg@10 {p['ndcg@10']['point']:.4f} "
            f"ild {p['intra_list_diversity@10']['point']:.4f} "
            f"coverage {p['category_coverage@10']['point']:.2f}"
        )


@rank_app.command("table")
def rank_table(size: str = typer.Option("large"), n_boot: int = 1000) -> None:
    """Every ranker on the validation day with paired deltas, and the gate's side files."""
    from lede.models.prepare import work_dir
    from lede.report.ranking import build_rankers, gate_files, table

    train, dev, category = _mind(size)
    baselines = json.loads(_results(f"baselines-mind-{size}.json").read_text(encoding="utf-8"))
    w = work_dir(size)
    runs = data_dir() / "runs"
    # NRMS was run on MIND-large only; its scores are not offered to any other size's table.
    external = {
        "nrms": [runs / "nrms-out" / "scores.parquet"] if size == "large" else [],
        "twotower": sorted((w / "twotower").glob("seed*/scores.parquet")),
        "reranker": [w / "crossenc" / "scores.parquet"],
    }
    external = {k: v for k, v in external.items() if v and all(p.exists() for p in v)}
    rankers = build_rankers(train, dev, category, baselines["choices"], external)
    out = table(rankers, n_boot)
    out["dataset"] = f"mind-{size}, validation day"
    _write_json(_results(f"ranking-mind-{size}.json"), out)
    for p in gate_files(rankers, data_dir() / "gate" / f"mind-{size}", f"ranking-mind-{size}"):
        typer.echo(f"gate side file {p}")
    for name, r in out["rankers"].items():
        typer.echo(f"{name:<11} ndcg@10 {r['ndcg@10']['point']:.4f} auc {r['auc']['point']:.4f}")


@sim_app.command("fit")
def sim_fit() -> None:
    """Fit, calibrate and check the simulated reader on MIND-large, and write the loop's world."""
    from lede.models.prepare import environment, load_mind, load_text_vectors, work_dir
    from lede.sim import prepare

    m = load_mind("large")
    model, table, record = prepare.fit_reader(
        m, load_text_vectors("large", m.stories), log=typer.echo
    )
    folder = work_dir("large") / "sim"
    model.save(folder)
    w = prepare.world(m, table)
    prepare.save(w, folder)
    record["world"] = {"readers": len(w.histories), "stories_by_day": [len(p) for p in w.pools]}
    record["environment"] = environment(SIM_PACKAGES)
    _write_json(_results("simulator-reader.json"), record)
    v = record["validation_day"]
    typer.echo(
        f"auc {v['auc']['point']:.4f} ndcg@10 {v['ndcg@10']['point']:.4f} "
        f"rate {v['predicted_rate']:.4f} against {v['logged_rate']:.4f}, "
        f"gap by category {v['by_category']['mean_absolute_gap']:.4f}"
    )


@sim_app.command("run")
def sim_run(
    condition: str = typer.Argument(..., help="naive, weighted, explore, both, mmr or frozen"),
    eta: float = typer.Option(1.0, help="examination at place r is r to the minus eta"),
    alpha: float = typer.Option(0.05, help="how far each click moves the reader's interests"),
    seed: int = typer.Option(0),
    rounds: int = typer.Option(30),
    readers: int = typer.Option(50_000),
    threads: int = typer.Option(2),
    out: str = typer.Option(
        "", help="folder for the record; the data directory's runs/sim if empty"
    ),
) -> None:
    """One feed for thirty rounds, in this process. A run already on file is not repeated."""
    from lede.sim.grid import run_one

    folder = Path(out) if out else data_dir() / "runs" / "sim"
    path = run_one(folder, condition, eta, alpha, seed, rounds, readers, threads)
    rec = json.loads(path.read_text(encoding="utf-8"))
    e = [r["entropy"] for r in rec["rounds"]]
    typer.echo(f"{path.stem}: entropy {e[0]:.3f} to {e[-1]:.3f}, {rec['seconds']:.0f} s")


@sim_app.command("grid")
def sim_grid(
    jobs: int = typer.Option(8, help="runs at once"),
    threads: int = typer.Option(2, help="threads each"),
    centre: bool = typer.Option(False, "--centre", help="only the centre variant"),
) -> None:
    """Six feeds, nine reader variants, three seeds: what is not on file yet."""
    from lede.sim.grid import run_grid

    failed = run_grid(data_dir() / "runs" / "sim", jobs, threads, centre, log=typer.echo)
    if failed:
        raise typer.Exit(1)


@sim_app.command("collect")
def sim_collect() -> None:
    """The runs on file into one result: counts and measures only."""
    from lede.models.prepare import environment
    from lede.sim.grid import collect

    out = collect(data_dir() / "runs" / "sim")
    out["environment"] = environment(SIM_PACKAGES)
    _write_json(_results("simulator-runs.json"), out)
    typer.echo(f"{len(out['runs'])} runs")


@app.command("report")
def report_cmd(
    check: bool = typer.Option(False, "--check", help="Refuse a page that is out of date"),
) -> None:
    """Fill the tables in the README and docs/simulator.md from manifests/results."""
    from lede.report.readme import report

    changed = report(repo_root(), check)
    typer.echo("tables updated" if changed else "tables are up to date")


@site_app.command("build")
def site_build() -> None:
    """Build site/ into site/out/ from manifests/results; nothing is published."""
    import subprocess

    from lede.site.build import build

    repo = repo_root()
    log = ["git", "-C", str(repo), "log", "-1", "--format=%h %cs"]
    version, built = subprocess.run(log, capture_output=True, text=True, check=True).stdout.split()
    typer.echo(f"built {build(repo, version, built)}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
