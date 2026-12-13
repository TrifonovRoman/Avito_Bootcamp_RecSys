"""Experiment logging to research/experiments.csv and paired bootstrap evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from .data import MESSAGE, PAIR, ROOT

EXPERIMENTS_CSV = ROOT / "research/experiments.csv"

CSV_COLUMNS = [
    "experiment_id",
    "description",
    "split_id",
    "config",
    "ndcg_at_10",
    "recall_at_100",
    "ndcg_positive",
    "recall_positive",
    "coverage",
    "ten_returned",
    "avoidable_short_lists",
    "insufficient_supply",
    "runtime_seconds",
    "model_seconds",
    "ms_per_request",
    "peak_memory_mb",
    "requests",
    "positive_requests",
    "commit",
    "history_sha256",
    "code_sha256",
    "status",
]


def compute_code_sha256(hashes: dict[str, str]) -> str:
    payload = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def append_experiment(
    run_dir: Path,
    description: str,
    config_path: str,
    status: str = "measured",
) -> dict[str, object]:
    """Read result.json from run_dir and append a row to research/experiments.csv."""
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise FileNotFoundError(f"Missing result.json in {run_dir}")
    res = json.loads(result_path.read_text())
    m = res["metrics"]
    experiment_id = run_dir.name

    # Check if already logged
    if EXPERIMENTS_CSV.exists():
        with EXPERIMENTS_CSV.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["experiment_id"] == experiment_id:
                    return row

    model_sec = float(res["model_or_read_seconds"])
    peak_mem = res.get("model_child_peak_memory_mb")
    if peak_mem is None:
        peak_mem = res["peak_memory_mb"]
    else:
        peak_mem = max(float(peak_mem), float(res["peak_memory_mb"]))

    history_sha = res["split_manifest"]["signature"]["history"]["sha256"]
    code_sha = compute_code_sha256(res.get("hashes", {}))

    row = {
        "experiment_id": experiment_id,
        "description": description,
        "split_id": res["split"],
        "config": config_path,
        "ndcg_at_10": m["ndcg_at_10"],
        "recall_at_100": m["recall_at_100"],
        "ndcg_positive": m["ndcg_positive"],
        "recall_positive": m["recall_positive"],
        "coverage": m["coverage"],
        "ten_returned": m["ten_returned"],
        "avoidable_short_lists": m["avoidable_short_lists"],
        "insufficient_supply": m["insufficient_supply"],
        "runtime_seconds": res["runtime_seconds"],
        "model_seconds": model_sec,
        "ms_per_request": res["amortized_ms_per_request"],
        "peak_memory_mb": peak_mem,
        "requests": m["requests"],
        "positive_requests": m["positive_requests"],
        "commit": res["commit"],
        "history_sha256": history_sha,
        "code_sha256": code_sha,
        "status": status,
    }

    write_header = not EXPERIMENTS_CSV.exists() or EXPERIMENTS_CSV.stat().st_size == 0
    with EXPERIMENTS_CSV.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return row


def _per_request_scores(
    req: pl.DataFrame,
    targets: pl.DataFrame,
    predictions_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-request NDCG@10 and Recall@100 aligned with req order."""
    pred = pl.read_parquet(predictions_path)
    if pred.height != req.height:
        raise ValueError(f"Row mismatch: pred={pred.height}, req={req.height}")

    labels: dict[str, set[int]] = defaultdict(set)
    for q, i in targets.iter_rows():
        labels[q].add(i)

    pred_map = dict(pred.select("request_id", "item_ids").iter_rows())
    gains = [1.0 / math.log2(n + 2) for n in range(10)]

    n = req.height
    ndcg = np.zeros(n, dtype=np.float64)
    recall = np.zeros(n, dtype=np.float64)
    for idx, q in enumerate(req["request_id"].to_list()):
        rel = labels.get(q)
        if not rel:
            continue
        ranked = pred_map[q]
        dcg = sum(g for g, item in zip(gains, ranked) if item in rel)
        idcg = sum(gains[: len(rel)])
        ndcg[idx] = dcg / idcg
        recall[idx] = len(rel.intersection(ranked[:100])) / len(rel)
    return ndcg, recall


def paired_bootstrap(
    split_dir: Path,
    pred_a_path: Path,
    pred_b_path: Path,
    n_boot: int = 1000,
    seed: int = 2027,
) -> dict[str, object]:
    """Paired bootstrap over users comparing pred_b (candidate) vs pred_a (baseline)."""
    req = pl.read_parquet(split_dir / "requests.parquet")
    targets = pl.read_parquet(split_dir / "targets.parquet")
    uh = pl.read_parquet(split_dir / "user_history.parquet")

    ndcg_a, rec_a = _per_request_scores(req, targets, pred_a_path)
    ndcg_b, rec_b = _per_request_scores(req, targets, pred_b_path)

    # Identify seen vs unseen targets per positive request
    seen_pairs = uh.filter(pl.col("event_type") != MESSAGE).select(PAIR).unique()
    tgt_with_user = targets.join(req.select("request_id", "user_id"), on="request_id")
    tgt_seen = (
        tgt_with_user.join(
            seen_pairs.with_columns(pl.lit(True).alias("is_seen")),
            on=PAIR,
            how="left",
        )
        .with_columns(pl.col("is_seen").fill_null(False))
        .group_by("request_id")
        .agg(
            any_seen=pl.col("is_seen").any(),
            all_seen=pl.col("is_seen").all(),
        )
    )
    req_flagged = req.select("request_id", "user_id").join(
        tgt_seen, on="request_id", how="left"
    )
    has_pos = req_flagged["any_seen"].is_not_null().to_numpy()
    has_seen = req_flagged["any_seen"].fill_null(False).to_numpy()
    unseen_only = has_pos & (~has_seen)

    # Aggregate by user for clustered bootstrap
    users = req["user_id"].to_numpy()
    uniq_users, inv = np.unique(users, return_inverse=True)
    n_users = len(uniq_users)
    n_req = len(users)

    d_ndcg = ndcg_b - ndcg_a
    d_rec = rec_b - rec_a

    u_ndcg = np.bincount(inv, weights=d_ndcg, minlength=n_users)
    u_rec = np.bincount(inv, weights=d_rec, minlength=n_users)
    u_cnt = np.bincount(inv, minlength=n_users)

    rng = np.random.default_rng(seed)
    boot_ndcg = np.empty(n_boot, dtype=np.float64)
    boot_rec = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_users, size=n_users)
        tot_req = u_cnt[idx].sum()
        boot_ndcg[b] = u_ndcg[idx].sum() / tot_req
        boot_rec[b] = u_rec[idx].sum() / tot_req

    summary = {
        "requests": n_req,
        "users": int(n_users),
        "a_ndcg_at_10": float(ndcg_a.mean()),
        "b_ndcg_at_10": float(ndcg_b.mean()),
        "delta_ndcg_at_10": float(d_ndcg.mean()),
        "ndcg_ci95": [float(np.percentile(boot_ndcg, 2.5)), float(np.percentile(boot_ndcg, 97.5))],
        "ndcg_p_one_sided": float(np.mean(boot_ndcg <= 0.0)),
        "a_recall_at_100": float(rec_a.mean()),
        "b_recall_at_100": float(rec_b.mean()),
        "delta_recall_at_100": float(d_rec.mean()),
        "recall_ci95": [float(np.percentile(boot_rec, 2.5)), float(np.percentile(boot_rec, 97.5))],
        "recall_p_one_sided": float(np.mean(boot_rec <= 0.0)),
        "seen_pos_count": int(has_seen.sum()),
        "seen_a_ndcg": float(ndcg_a[has_seen].mean()) if has_seen.any() else 0.0,
        "seen_b_ndcg": float(ndcg_b[has_seen].mean()) if has_seen.any() else 0.0,
        "seen_a_recall": float(rec_a[has_seen].mean()) if has_seen.any() else 0.0,
        "seen_b_recall": float(rec_b[has_seen].mean()) if has_seen.any() else 0.0,
        "unseen_pos_count": int(unseen_only.sum()),
        "unseen_a_ndcg": float(ndcg_a[unseen_only].mean()) if unseen_only.any() else 0.0,
        "unseen_b_ndcg": float(ndcg_b[unseen_only].mean()) if unseen_only.any() else 0.0,
        "unseen_a_recall": float(rec_a[unseen_only].mean()) if unseen_only.any() else 0.0,
        "unseen_b_recall": float(rec_b[unseen_only].mean()) if unseen_only.any() else 0.0,
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    log_p = sub.add_parser("log", help="Append run_dir/result.json to research/experiments.csv")
    log_p.add_argument("--run-dir", type=Path, required=True)
    log_p.add_argument("--description", required=True)
    log_p.add_argument("--config", required=True)
    log_p.add_argument("--status", default="measured")

    boot_p = sub.add_parser("bootstrap", help="Paired bootstrap over users")
    boot_p.add_argument("--split-dir", type=Path, required=True)
    boot_p.add_argument("--pred-a", type=Path, required=True)
    boot_p.add_argument("--pred-b", type=Path, required=True)
    boot_p.add_argument("--n-boot", type=int, default=1000)
    boot_p.add_argument("--seed", type=int, default=2027)

    args = p.parse_args()
    if args.cmd == "log":
        row = append_experiment(args.run_dir, args.description, args.config, args.status)
        print(json.dumps(row, indent=2))
    elif args.cmd == "bootstrap":
        res = paired_bootstrap(
            args.split_dir, args.pred_a, args.pred_b, n_boot=args.n_boot, seed=args.seed
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
