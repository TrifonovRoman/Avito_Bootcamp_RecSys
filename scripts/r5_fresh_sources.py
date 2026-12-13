"""Generate strictly chronological i2v_svd_emb, Two-Tower, and Session sources for m7, m6, val_m5."""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import growth_sessions as gs
import growth_tower as gt
import polars as pl
import torch

from recsys.data import CACHE, DAY, GROUP, MESSAGE, ROOT, TIME
from recsys.ltr.features_v2 import build_or_load_i2v_svd_embeddings

ART = ROOT / "artifacts"
FRESH_ROOT = ART / "round5/sources"
SPLITS = ("train_m7", "train_m6", "val_m5")


def main() -> None:
    t0 = time.perf_counter()
    FRESH_ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    # 1. Build missing i2v_svd_emb.npz caches for train_m7, train_m6, val_m5
    for s in SPLITS:
        sdir = ART / "train_splits" / s
        req = pl.read_parquet(sdir / "requests.parquet")
        print(f"[r5_sources] Ensuring i2v_svd_emb for {s}...", flush=True)
        build_or_load_i2v_svd_embeddings(sdir, req)
        gc.collect()

    # 2. Score full-group Two-Tower on m7, m6, m5 using growth/tower/model.pt (trained strictly on m14..m10!)
    t_dir = FRESH_ROOT / "tower"
    t_dir.mkdir(parents=True, exist_ok=True)
    model = gt.Towers(hard=False).eval()
    model.load_state_dict(torch.load(ART / "growth/tower/model.pt", map_location="cpu"))
    for s in SPLITS:
        if not (t_dir / f"full_{s}.parquet").exists():
            print(f"[r5_sources] Two-Tower scoring {s}...", flush=True)
            gt.prepare(s, t_dir, False, model)
            gc.collect()
        else:
            print(f"[r5_sources] tower/full_{s} exists, skipping.", flush=True)

    # 3. Unsupervised Session-based retrieval on m7, m6, m5 (14d window strictly <= cutoff)
    sess_dir = FRESH_ROOT / "sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = sess_dir / "events"
    if not ev_dir.exists():
        print("[r5_sources] Partitioning [-22d, -5d] events for sessions...", flush=True)
        with tempfile.TemporaryDirectory(dir=sess_dir) as temp:
            parts = pl.PartitionBy(temp, key={"part": pl.col("user_id") % 48}, include_key=False)
            (
                pl.scan_parquet(CACHE / "shards/shard=*/*.parquet")
                .filter(pl.col(TIME).is_between(-22 * DAY, -5 * DAY))
                .select(
                    "user_id",
                    "item_id",
                    *GROUP,
                    (pl.col(TIME) // 1_000_000).cast(pl.Int32).alias("t"),
                    pl.when(pl.col("event_type") == MESSAGE)
                    .then(3)
                    .when(pl.col("event_type") == "favorite")
                    .then(2)
                    .otherwise(1)
                    .cast(pl.Int8)
                    .alias("kind"),
                )
                .sink_parquet(parts, mkdir=True, compression="lz4", row_group_size=80000)
            )
            Path(temp).rename(ev_dir)

    gs.OUT = sess_dir
    ev_paths = sorted(ev_dir.glob("part=*/*.parquet"))
    C = pl.col
    Q, I, U, A, L = "request_id", "item_id", "user_id", "anchor_item_id", "location_id"
    for s in SPLITS:
        out_p = sess_dir / f"{s}.parquet"
        if out_p.exists():
            print(f"[r5_sources] sessions/{s} exists, skipping.", flush=True)
            continue
        sdir = ART / "train_splits" / s
        manifest = json.loads((sdir / "manifest.json").read_text())
        cut_us = int(manifest["cutoff_us"])
        cut_s = cut_us // 1_000_000
        print(f"[r5_sources] Sessions building {s} (cutoff={cut_us / DAY:.1f}d)...", flush=True)
        targets = pl.read_parquet(sdir / "targets.parquet")
        req = pl.read_parquet(sdir / "requests.parquet").join(targets, on=Q, how="semi").with_row_index("rid")
        hist = pl.read_parquet(sdir / "user_history.parquet").join(req, on=[U, *GROUP])
        stat_path = ART / "cache" / manifest["signature"]["split"] / "item_stats.parquet"
        stats = pl.scan_parquet(stat_path).select(
            I, *GROUP, L, "uniq_users_14d", "views_24h", "views_6h", "msgs_14d", "fresh_score"
        ).collect(engine="streaming")
        s_hist = (
            hist.filter(C(TIME) <= cut_us)
            .with_columns(
                w=(
                    pl.when(C("event_type") == MESSAGE).then(2.5)
                    .when(C("event_type") == "favorite").then(1.8)
                    .otherwise(1.0)
                    * ((C(TIME) - cut_us).cast(pl.Float64) / (4 * DAY)).exp()
                ).cast(pl.Float32)
            )
            .group_by("rid", U, I)
            .agg(C("w").sum())
            .sort(["rid", "w", I], descending=[False, True, False])
            .group_by("rid")
            .head(12)
            .rename({U: "owner"})
        )
        anc_seeds = req.select("rid", C(U).alias("owner"), C(A).alias(I), pl.lit(2.0, dtype=pl.Float32).alias("w"))
        seeds = (
            pl.concat([s_hist, anc_seeds])
            .group_by("rid", "owner", I)
            .agg(C("w").max())
            .with_columns(C("rid").cast(pl.UInt32))
        )
        parts_dir = sess_dir / f"{s}_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        for k, ep in enumerate(ev_paths):
            po = parts_dir / f"{k:02d}.parquet"
            if not po.exists():
                res = gs.lookup(ep, seeds, cutoff=cut_s)
                if res is not None and len(res):
                    res.write_parquet(po)
                else:
                    pl.DataFrame(
                        schema={"rid": pl.UInt32, I: pl.Int32, "sess_knn": pl.Float32, "sess_next": pl.Float32, "sess_msg": pl.Float32}
                    ).write_parquet(po)
        graph = (
            pl.scan_parquet(parts_dir / "*.parquet")
            .group_by("rid", I)
            .agg(
                C("sess_knn").cast(pl.Float64).sum().cast(pl.Float32),
                C("sess_next").cast(pl.Float64).sum().cast(pl.Float32),
                C("sess_msg").cast(pl.Float64).sum().cast(pl.Float32),
            )
            .collect(engine="streaming")
        )
        anc_loc = req.select("rid", A).join(stats.select(C(I).alias(A), C(L).alias("anc_loc")), on=A, how="left")
        u_loc = (
            hist.join(stats.select(I, L), on=I, how="inner")
            .group_by("rid", L)
            .agg(pl.len().cast(pl.Float32).alias("loc_hits"))
            .with_columns(sess_geo=(C("loc_hits") / (C("loc_hits").sum().over("rid") + 2.0)).cast(pl.Float32))
            .select("rid", L, "sess_geo")
        )
        blocked = pl.read_parquet(sdir / "blocked.parquet")
        scored = (
            graph.lazy()
            .join(req.select("rid", Q, U, A, *GROUP).lazy(), on="rid", how="inner")
            .join(stats.lazy(), on=[I, *GROUP], how="inner")
            .filter(C(I) != C(A))
            .join(blocked.lazy(), on=[U, I], how="anti")
            .join(anc_loc.select("rid", "anc_loc").lazy(), on="rid", how="left")
            .join(u_loc.lazy(), on=["rid", L], how="left")
            .with_columns(
                sess_geo=(
                    C("sess_geo").fill_null(0.0)
                    + pl.when(C(L) == C("anc_loc")).then(0.35).otherwise(0.0)
                ).cast(pl.Float32),
                sess_local=(
                    (C("views_24h").log1p() + 0.5 * C("views_6h").log1p() + C("msgs_14d").log1p())
                    * (0.5 + C("fresh_score").clip(0.0, 2.0))
                ).cast(pl.Float32),
            )
            .with_columns(
                graph_raw=(
                    (C("sess_knn") + 2.0 * C("sess_next") + 3.0 * C("sess_msg"))
                    / (C("uniq_users_14d") + 3.0).pow(0.4)
                ).cast(pl.Float32)
            )
            .with_columns(
                score=(
                    C("graph_raw").log1p() * (1.0 + 0.4 * C("sess_geo"))
                    + 0.08 * C("sess_local")
                ).cast(pl.Float32)
            )
            .sort([Q, "score", I], descending=[False, True, False])
            .group_by(Q)
            .head(200)
            .select(Q, I, "score", "sess_knn", "sess_next", "sess_msg", "sess_geo", "sess_local")
            .collect(engine="streaming")
        )
        scored.write_parquet(out_p)
        print(f"[r5_sources] saved sessions/{s}: rows={scored.height}", flush=True)
        gc.collect()

    print(f"[r5_sources] Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
