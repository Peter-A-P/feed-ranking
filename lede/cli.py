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
app.add_typer(data_app, name="data")
app.add_typer(ope_app, name="ope")
app.add_typer(ops_app, name="ops")
app.add_typer(rank_app, name="rank")
app.add_typer(eval_app, name="eval")
app.add_typer(features_app, name="features")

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
) -> None:
    """Rent one pod with a public IP, wait for its SSH port, print id, host, port and price."""
    from lede import env
    from lede.ops.pod import Pods, PodSpec
    from lede.ops.watchdog import key_from_env

    env.load()
    pods = Pods(key_from_env())
    key = public_key_file.read_text(encoding="utf-8") if public_key_file.is_file() else ""
    pod_id, cost = pods.deploy(PodSpec(name, gpu, cloud=cloud, public_key=key))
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


def main() -> None:
    app()


if __name__ == "__main__":
    main()
