"""Review the earlier study, establish statistical baselines, then optionally evaluate ML."""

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
    p.add_argument("action", choices=["demo", "audit", "evidence", "run"])
    p.add_argument("--data", type=Path, help="Private .xlsx or coded .csv (default ITHRA_DATA)")
    p.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "Ithra_XAI",
        help="Parent outside this checkout. Every run creates a new directory.",
    )
    p.add_argument("--prior", type=Path, help="Prior UCLA aggregate ZIP or tables directory")
    p.add_argument(
        "--reference",
        type=Path,
        help="Completed statistics run directory for paired ML comparisons",
    )
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    p.add_argument("--validation", choices=["cv", "loco", "both"], default="both")
    p.add_argument("--weights", choices=["weighted", "unweighted", "both"], default="both")
    p.add_argument(
        "--stages",
        nargs="+",
        choices=["statistics", "association", "prediction", "profiles"],
        help="Survey default: association statistics. Prediction and profiling are opt-in.",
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
    if args.stages is None:
        args.stages = {
            "demo": ["association", "prediction", "profiles"],
            "run": ["association", "statistics"],
        }.get(args.action, [])
    if args.action == "evidence" and (
        not args.prior or args.data or args.stages or args.reference
    ):
        p.error("Use evidence --prior ARCHIVE without a workbook or model stages")
    if args.action in {"demo", "audit"} and args.prior:
        p.error("Prior study evidence belongs only in evidence or a primary survey run")
    if args.prior and (
        args.sensitivity != "primary" or (args.action == "run" and "statistics" not in args.stages)
    ):
        p.error("Import the prior study with primary statistics only")
    if args.reference and ("prediction" not in args.stages or "statistics" in args.stages):
        p.error("Use --reference only with a separate prediction stage")
    if args.action in {"evidence", "audit"} and args.stages:
        p.error("This action does not run model stages")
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
    if args.action == "evidence":
        return args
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


def create_folder(args, source):
    root = private_path(args.output)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=root, prefix=f"{source}-{args.sensitivity}-"))
    print(f"Run directory: {run}", flush=True)
    return run


def prior_study(args, run):
    from .legacy import import_evidence

    print("Reviewing the earlier four-model study from saved tables", flush=True)
    result = import_evidence(private_path(args.prior), run / "01_endorsement")
    return {
        "source_commit": "855b56b4cf0d354be0c37f7e7bb77f785ee3a8bb",
        "source_repository": "MaisAlkhateeb/Ithra-LLM-Analysis",
        "input": "saved aggregate tables",
        "audit": result,
    }


def finish(run, manifest):
    manifest["status"] = "completed"
    write_json(run / "manifest.json", manifest)
    archive = bundle(run)
    print(f"COMPLETE | {archive}", flush=True)
    return archive


def execute(args):
    if args.action == "evidence":
        run = create_folder(args, "evidence")
        return finish(
            run,
            {
                "source": "aggregate",
                "version": __version__,
                "prior": prior_study(args, run),
                "stages": [],
                "refits": 0,
            },
        )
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
    run = create_folder(args, source)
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
    config = {
        k: v for k, v in vars(args).items() if k not in ("data", "output", "prior", "reference")
    }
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
    # Check the exact same ordered analytic inputs before comparing independent runs.
    from .paired import check_reference, cohort_digest, compare_runs

    manifest["cohort_digest"] = cohort_digest(df)
    if args.prior:
        prior = prior_study(args, run)
        if (
            prior["audit"]["eligible"] != len(df)
            or prior["audit"]["countries"] != df.country.nunique()
        ):
            raise ValueError("Previous evidence and current cohort counts differ")
        from .legacy import match_counts
        match_counts(df,run/"01_endorsement"/"tables")
        manifest["prior"] = prior
    write_json(run / "manifest.json", manifest)
    schemes = ["cv", "loco"] if args.validation == "both" else [args.validation]
    modes = ["unweighted", "weighted"] if args.weights == "both" else [args.weights]
    reference = private_path(args.reference) if args.reference else None
    if reference:
        check_reference(reference, manifest, modes, schemes)
    for mode in modes:
        target = run / mode
        target.mkdir()
        weighted = mode == "weighted"
        if "association" in args.stages:
            print(f"Descriptive regression, {mode}", flush=True)
            associations(df, weighted, items).to_csv(target / "associations.csv", index=False)
        if "statistics" in args.stages:
            from .statistics_first import run_statistics

            for scheme in schemes:
                print(f"Statistical baselines, {mode}, {scheme}", flush=True)
                run_statistics(
                    df,
                    target / "statistics" / scheme,
                    weighted=weighted,
                    scheme=scheme,
                    folds=args.folds,
                    seed=args.seed,
                    items=items,
                )
    if "statistics" in args.stages:
        manifest["baseline_checksums"] = {
            str(f.relative_to(run)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in run.glob("*/statistics/*/country_sums.csv")
        }
        reference = run
    for mode in modes:
        weighted = mode == "weighted"
        target = run / mode
        label = f"{source.capitalize()} · {args.sensitivity} · {mode}"
        if "prediction" in args.stages:
            for scheme in schemes:
                print(f"Prediction, {mode}, {scheme}", flush=True)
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
                if reference:
                    compare_runs(
                        reference / mode / "statistics" / scheme, target / scheme, args.seed
                    )
        if "profiles" in args.stages:
            print("Estimating outcome-blind profiles", flush=True)
            run_profiles(
                df, target / "profiles", weighted, args.seed, args.max_classes, args.starts
            )
            plot_profiles(target / "profiles", label + " · LLM-R profiles")
    return finish(run, manifest)


if __name__ == "__main__":
    os.umask(0o077)
    execute(parse())
