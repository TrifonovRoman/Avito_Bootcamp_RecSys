"""Run a reference model or evaluate rankings exported by another model."""

import argparse
import json
import os
import platform
import resource
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
from recsys.baselines import recommend
from recsys.data import CACHE, CFG, ROOT, fingerprint
from recsys.metrics import evaluate, read_rankings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=CFG["cutoff_days"], required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--baseline", choices=["popularity", "history", "hybrid", "history_anchor"]
    )
    group.add_argument("--predictions", type=Path)
    group.add_argument(
        "--model-command",
        nargs=argparse.REMAINDER,
        help="Run a model writing Parquet to $RECSYS_PREDICTIONS (put this option last)",
    )
    p.add_argument("--config", type=Path, help="Model configuration (JSON)")
    args = p.parse_args()
    directory = CACHE / args.split
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["signature"]["config"] != CFG:
        raise ValueError("Split configuration changed. Rebuild the split.")
    config_path = args.config or (
        ROOT / "configs/baselines.json" if args.baseline else None
    )
    config = json.loads(config_path.read_text()) if config_path else {}
    run_root = ROOT / "artifacts/runs"
    run_root.mkdir(parents=True, exist_ok=True)
    run = Path(
        tempfile.mkdtemp(
            prefix=f"{args.split}-{args.baseline or 'external'}-", dir=run_root
        )
    )
    config_copy = run / "model_config.json"
    config_copy.write_text(json.dumps(config, indent=2))
    child_rss = None
    start = time.perf_counter()
    if args.baseline:
        pred, limit = recommend(directory, args.baseline, config), 100
    elif args.model_command:
        output = run / "predictions.parquet"
        env = dict(
            os.environ,
            RECSYS_SPLIT=str(directory),
            RECSYS_PREDICTIONS=str(output),
            RECSYS_CONFIG=str(config_copy),
        )
        with (run / "model.log").open("w") as log:
            subprocess.run(
                args.model_command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        pred, limit = read_rankings(output)
    else:
        pred, limit = read_rankings(args.predictions)
    elapsed = time.perf_counter() - start
    metrics = evaluate(directory, pred, limit=limit)
    total = time.perf_counter() - start
    if not args.model_command:
        pred.write_parquet(run / "predictions.parquet")
    files = [
        *sorted((ROOT / "src/recsys").glob("*.py")),
        Path(__file__).resolve(),
        ROOT / "uv.lock",
    ]
    result = {
        "split": args.split,
        "baseline": args.baseline,
        "config": CFG,
        "split_manifest": manifest,
        "model_config": config,
        "model_command": args.model_command,
        "model_child_peak_memory_mb": child_rss
        / (1024**2 if platform.system() == "Darwin" else 1024)
        if child_rss is not None
        else None,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "model_or_read_seconds": elapsed,
        "evaluation_seconds": total - elapsed,
        "runtime_seconds": total,
        "amortized_ms_per_request": 1000 * elapsed / pred.height,
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if platform.system() == "Darwin" else 1024),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "hashes": {str(f.relative_to(ROOT)): fingerprint(f) for f in files},
        "prediction_sha256": fingerprint(
            args.predictions or run / "predictions.parquet"
        ),
        "threads": os.environ["POLARS_MAX_THREADS"],
        "metrics": metrics,
    }
    (run / "result.json").write_text(json.dumps(result, indent=2))
    print(run, json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
