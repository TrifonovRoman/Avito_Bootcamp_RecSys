"""End-to-end reproducible pipeline for the final Grand 70/30 solution (Stepik NDCG@10 = 0.19031).

Usage:
    # Full training + validation (val_m9, dev1, dev2) + official inference & validation:
    .venv/bin/python scripts/run_final_pipeline.py --mode all

    # Training & local validation only:
    .venv/bin/python scripts/run_final_pipeline.py --mode train

    # Production batch inference on official test split (uses trained artifacts, ~17 min on 8-core CPU):
    .venv/bin/python scripts/run_final_pipeline.py --mode infer

    # Print exact execution plan without running:
    .venv/bin/python scripts/run_final_pipeline.py --mode all --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

TRAIN_STEPS: list[tuple[str, list[str]]] = [
    (
        "1. Prepare dev1/dev2 temporal snapshots (strictly <= T)",
        ["prepare.py", "dev1", "dev2"],
    ),
    (
        "2. Build base Stage-1 LTR slices & caches (train_m14..m10, val_m9, dev1, dev2)",
        ["build_ltr_slice.py", "--name", "train_m14", "--cutoff-days", "-14"],
    ),
    (
        "3. Build base Stage-1 LTR slice train_m13",
        ["build_ltr_slice.py", "--name", "train_m13", "--cutoff-days", "-13"],
    ),
    (
        "4. Build base Stage-1 LTR slice train_m12",
        ["build_ltr_slice.py", "--name", "train_m12", "--cutoff-days", "-12"],
    ),
    (
        "5. Build base Stage-1 LTR slice train_m11",
        ["build_ltr_slice.py", "--name", "train_m11", "--cutoff-days", "-11"],
    ),
    (
        "6. Build base Stage-1 LTR slice train_m10",
        ["build_ltr_slice.py", "--name", "train_m10", "--cutoff-days", "-10"],
    ),
    (
        "7. Build base Stage-1 LTR slice val_m9",
        ["build_ltr_slice.py", "--name", "val_m9", "--cutoff-days", "-9"],
    ),
    (
        "8. Build base Stage-1 LTR slices dev1 and dev2",
        ["build_ltr_slice.py", "--name", "dev1"],
    ),
    (
        "9. Build base Stage-1 LTR slice dev2",
        ["build_ltr_slice.py", "--name", "dev2"],
    ),
    (
        "10. Train Temporal Two-Tower on m14..m10 and score val_m9, dev1, dev2",
        ["growth_tower.py"],
    ),
    (
        "11. Build Session-based retrieval for val_m9, dev1, dev2",
        ["growth_sessions.py", "val_m9", "dev1", "dev2"],
    ),
    (
        "12. Train chronological Two-Tower on m14..m12 and score train_m11, train_m10",
        ["r2_days.py", "tower"],
    ),
    (
        "13. Build Session-based retrieval for train_m11, train_m10",
        ["r2_days.py", "sessions"],
    ),
    (
        "14. Train chronological Two-Tower ([m14]->m13, [m14,m13]->m12) & Sessions",
        ["r4_prep_sources.py"],
    ),
    (
        "15. Build unified 130-feature expanded pools (dev1, dev2, val_m9, train_m10..m13)",
        ["r4_build_pool.py", "dev1", "dev2", "val_m9", "train_m10", "train_m11", "train_m12", "train_m13"],
    ),
    (
        "16. Train LightGBM Funnel + View-Graded Multi-Task ExtraTrees (separate process)",
        ["r4_train_gbdt.py"],
    ),
    (
        "17. Train XGBoost Hist Funnel + CatBoost Oblivious Funnel",
        ["r4_train_funnels_multi.py"],
    ),
    (
        "18. Train Expanded Cross-Candidate SetRank Transformer (PyTorch process)",
        ["r4_train_setrank.py"],
    ),
    (
        "19. Evaluate all models & ensembles on val_m9, dev1, dev2",
        ["r4_compare.py"],
    ),
]

INFER_STEPS: list[tuple[str, list[str]]] = [
    (
        "1. Prepare official active catalog, user history <= 0, blocked contacts <= 0",
        ["prepare_official.py"],
    ),
    (
        "2. Build official base Stage-1 cache (item_stats, covis, global_svd_emb, base 180)",
        ["build_ltr_slice.py", "--name", "official"],
    ),
    (
        "3. Retrieve official Two-Tower top-200 candidates (active catalog, cutoff=0)",
        ["r4_official_sources.py", "tower"],
    ),
    (
        "4. Retrieve official Session-based candidates (14d window <= 0)",
        ["r4_official_sources.py", "sessions"],
    ),
    (
        "5. Build official expanded 130-feature pool (31,038 requests, ~9.67M pairs)",
        ["r4_official_pool.py"],
    ),
    (
        "6. Score official pool with 3-family Funnel Trio (LightGBM + XGBoost + CatBoost)",
        ["r4_official_submit.py"],
    ),
    (
        "7. Score official pool with View-Graded Multi-Task ExtraTrees",
        ["r4_score_mt_official.py"],
    ),
    (
        "8. Score Expanded SetRank, blend grand_70_30, write & validate final CSV",
        ["r4_score_sr_and_submit.py"],
    ),
]


def run_step(title: str, args: list[str], *, dry_run: bool) -> None:
    cmd = [sys.executable, "-u", str(SCRIPTS / args[0]), *args[1:]]
    print(f"\n=== {title} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    if dry_run:
        return
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"Completed in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("train", "infer", "all"),
        default="infer",
        help="Pipeline stage to run (default: infer)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them",
    )
    args = parser.parse_args()

    steps: list[tuple[str, list[str]]] = []
    if args.mode in ("train", "all"):
        steps.extend(TRAIN_STEPS)
    if args.mode in ("infer", "all"):
        steps.extend(INFER_STEPS)

    t_all = time.perf_counter()
    for title, step_args in steps:
        run_step(title, step_args, dry_run=args.dry_run)
    if not args.dry_run:
        print(f"\n[run_final_pipeline] Finished mode={args.mode} in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
