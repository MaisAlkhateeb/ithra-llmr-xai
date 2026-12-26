"""Run a synthetic demonstration, audit an export or analyse a new private run."""

import argparse
import hashlib
import json
import os
import platform
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import __version__
from .analysis import associations, plot_benchmark, plot_profiles
from .data import demo_cohort, load_cohort
from .profiles import run_profiles
from .validation import ITEMS, MODELS, benchmark

ROOT = Path(__file__).resolve().parents[1]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["demo", "audit", "run"])
    p.add_argument("--data", type=Path, help="Private .xlsx or coded .csv (default ITHRA_DATA)")
    p.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "Ithra_XAI",
        help="Parent outside this checkout. Every run creates a new directory.",
    )
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--validation", choices=["cv", "loco", "both"], default="both")
    p.add_argument("--weights", choices=["weighted", "unweighted", "both"], default="both")
    p.add_argument(
        "--stages",
        nargs="+",
        choices=["association", "prediction", "profiles"],
        default=["association", "prediction", "profiles"],
    )
    p.add_argument("--sensitivity", choices=["primary", "complete", "omit-r9"], default="primary")
    p.add_argument("--no-explain", action="store_true", help="Skip XGBoost explanations")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--folds", type=int)
    p.add_argument("--trees", type=int)
    p.add_argument("--max-classes", type=int, default=5)
    p.add_argument("--starts", type=int)
    p.add_argument("--expected-eligible", type=int, default=32787)
    p.add_argument("--expected-countries", type=int, default=50)
    args = p.parse_args(argv)
    demo = args.action == "demo"
    for field, default in [
        ("folds", 3 if demo else 5),
        ("trees", 12 if demo else 200),
        ("starts", 2 if demo else 8),
    ]:
        if getattr(args, field) is None:
            setattr(args, field, default)
    if (
        args.seed < 0
        or args.folds < 2
        or min(args.jobs, args.trees, args.starts, args.max_classes) < 1
    ):
        p.error("Require nonnegative seed, folds >= 2 and positive model settings")
    if len(set(args.models)) != len(args.models):
        p.error("Duplicate models")
    if demo and args.data is not None:
        p.error("demo creates synthetic records and cannot use --data")
    if not demo and not args.data:
        if not os.getenv("ITHRA_DATA"):
            p.error("Set ITHRA_DATA or pass --data")
        args.data = Path(os.environ["ITHRA_DATA"])
    if args.sensitivity == "omit-r9":
        if args.stages == ["profiles"]:
            p.error("Six-item profiling requires the primary or complete analysis")
        args.stages = [s for s in args.stages if s != "profiles"]
    return args


def private_path(path):
    path = path.expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("Keep data and outputs outside this checkout")
    return path


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def bundle(run):
    archive = run / (run.name + ".zip")
    files = sorted(f for f in run.rglob("*") if f.is_file())
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(run))
    with ZipFile(archive) as z:
        if z.testzip() is not None:
            raise OSError("Archive check failed")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n")
    return archive


def execute(args):
    demo = args.action == "demo"
    source = "synthetic" if demo else "survey"
    df, audit = demo_cohort(args.seed) if demo else load_cohort(private_path(args.data))
    print(json.dumps(audit, indent=2))
    if args.action == "audit":
        return
    if not demo and (
        audit["eligible"] != args.expected_eligible
        or audit["eligible_countries"] != args.expected_countries
    ):
        raise ValueError(
            "Unexpected eligible sample or country count. Check the audit and source version."
        )
    if args.sensitivity == "complete":
        df = df.dropna(subset=ITEMS).reset_index(drop=True)
    items = [i for i in ITEMS if not (i == "i3" and args.sensitivity == "omit-r9")]
    audit["analysis_n"] = len(df)
    root = private_path(args.output)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=root, prefix=f"{source}-{args.sensitivity}-"))
    print(f"Run directory: {run}", flush=True)
    packages = {}
    for name in [
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "python-calamine",
        "xgboost",
        "xgboost-cpu",
        "catboost",
        "threadpoolctl",
    ]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    config = {k: v for k, v in vars(args).items() if k not in ("data", "output")}
    manifest = {
        "source": source,
        "status": "started",
        "version": __version__,
        "python": platform.python_version(),
        "packages": packages,
        "analysis": config,
        "audit": audit,
        "items": items,
        "code_sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted((ROOT / "llmr").glob("*.py"))
        },
    }
    write_json(run / "manifest.json", manifest)
    schemes = ["cv", "loco"] if args.validation == "both" else [args.validation]
    modes = ["unweighted", "weighted"] if args.weights == "both" else [args.weights]
    for mode in modes:
        weighted = mode == "weighted"
        target = run / mode
        target.mkdir()
        label = f"{source.capitalize()} · {args.sensitivity} · {mode}"
        print(label, flush=True)
        if "association" in args.stages:
            associations(df, weighted, items).to_csv(target / "associations.csv", index=False)
        if "prediction" in args.stages:
            for scheme in schemes:
                scores = benchmark(
                    df,
                    target / scheme,
                    weighted=weighted,
                    scheme=scheme,
                    models=args.models,
                    folds=args.folds,
                    trees=args.trees,
                    seed=args.seed,
                    jobs=args.jobs,
                    explain=not args.no_explain,
                    items=items,
                )
                plot_benchmark(
                    scores, target / scheme / "performance.png", label + " · " + scheme.upper()
                )
        if "profiles" in args.stages:
            print("  Estimating outcome-blind profiles", flush=True)
            run_profiles(
                df, target / "profiles", weighted, args.seed, args.max_classes, args.starts
            )
            plot_profiles(target / "profiles", label + " · LLM-R profiles")
    manifest["status"] = "completed"
    write_json(run / "manifest.json", manifest)
    archive = bundle(run)
    print(f"COMPLETE | {archive}", flush=True)
    return archive


if __name__ == "__main__":
    os.umask(0o077)
    execute(parse())
