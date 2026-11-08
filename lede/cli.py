"""The `lede` command line. Commands are added as the weeks build them (PLAN.md section 4)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

from lede.paths import data_dir, repo_root

app = typer.Typer(no_args_is_help=True, add_completion=False)
data_app = typer.Typer(no_args_is_help=True, help="Fetch, verify and split the datasets.")
ope_app = typer.Typer(no_args_is_help=True, help="Off-policy estimates and the seal.")
ops_app = typer.Typer(no_args_is_help=True, help="Rented-machine guards.")
app.add_typer(data_app, name="data")
app.add_typer(ope_app, name="ope")
app.add_typer(ops_app, name="ops")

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
