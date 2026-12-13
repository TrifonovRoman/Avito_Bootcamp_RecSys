"""Generate Two-Tower top-200 and Session-based candidates for the official test split (cutoff=0)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

from recsys.data import CACHE, DAY, GROUP, MESSAGE, ROOT, TIME, raw

ART = ROOT / "artifacts"
SDIR = ART / "train_splits/official"
CDIR = ART / "cache/official"
DEST = ART / "round4/official"
Q, I, U, A, L = "request_id", "item_id", "user_id", "anchor_item_id", "location_id"
C = pl.col


def run_tower() -> None:
    import torch
    from growth_tower import F as TOWER_F
    from growth_tower import Towers, contexts

    t0 = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    out_path = DEST / "tower_full.parquet"
    if out_path.exists():
        print("[r4_official] tower_full.parquet already exists, skipping.", flush=True)
        return

    torch.set_num_threads(2)
    manifest = json.loads((SDIR / "manifest.json").read_text())
    cut = int(manifest["cutoff_us"])
    assert cut == 0
    for fn in ("global_svd_emb", "item_stats"):
        assert json.loads((CDIR / f"{fn}.meta.json").read_text())["cutoff_us"] == cut

    req = pl.read_parquet(SDIR / "requests.parquet").sort(Q).with_row_index("q")
    catalog = pl.read_parquet(raw("catalog")).select(I, *GROUP).unique()

    with np.load(CDIR / "global_svd_emb.npz") as z:
        svd_ids = z["item_ids"]
        svd_emb = z["embeddings"]

    def lookup(ids: np.ndarray) -> np.ndarray:
        ix = svd_ids.searchsorted(ids).clip(max=len(svd_ids) - 1)
        out = svd_emb[ix].astype(np.float32)
        out[svd_ids[ix] != ids] = 0.0
        return out

    user, seq = contexts(SDIR, req, cut, lookup)

    # Restrict strictly to active catalog items!
    item_stats = (
        pl.scan_parquet(CDIR / "item_stats.parquet")
        .select(*GROUP, I, L, *TOWER_F)
        .join(catalog.lazy(), on=[I, *GROUP], how="semi")
        .collect(engine="streaming")
    )
    anchor_loc = (
        req.select("q", A)
        .join(item_stats.select(pl.col(I).alias(A), L), on=A, how="left")
        .sort("q")[L]
        .fill_null(-1)
        .to_numpy()
    )
    blocked: dict[int, list[int]] = defaultdict(list)
    for u, it in pl.read_parquet(SDIR / "blocked.parquet").iter_rows():
        blocked[int(u)].append(int(it))

    model = Towers(hard=False).eval()
    model.load_state_dict(torch.load(ART / "growth/tower/model.pt", map_location="cpu"))

    with torch.no_grad():
        a = model.user(torch.from_numpy(user)).numpy()
    spectral = np.einsum("qk,qkd->qd", a[:, :5], seq)

    # Group requests by (microcat_id, region_id)
    req_by_grp: dict[tuple[int, int], list[tuple[int, str, int, int]]] = defaultdict(list)
    for q_idx, req_id, u_id, anc_id, cat_id, reg_id in req.select("q", Q, U, A, *GROUP).iter_rows():
        req_by_grp[(int(cat_id), int(reg_id))].append((int(q_idx), req_id, int(u_id), int(anc_id)))

    rows_q: list[str] = []
    rows_i: list[np.ndarray] = []
    rows_s: list[np.ndarray] = []
    n_done = 0

    with torch.no_grad():
        for key, group in item_stats.partition_by(GROUP, as_dict=True).items():
            rq_list = req_by_grp.get((int(key[0]), int(key[1])))
            if not rq_list:
                continue
            group = group.sort(I)
            ids = group[I].to_numpy()
            loc = group[L].fill_null(-2).to_numpy()
            e = lookup(ids)
            vals = np.log1p(group.select(TOWER_F).fill_null(0.0).to_numpy().astype(np.float32).clip(min=0.0)) / 3.0
            x = np.column_stack([vals, np.linalg.norm(e, axis=1)]).astype(np.float32)
            b = model.item(torch.from_numpy(x)).numpy()
            e *= 1.0 / (1.0 + np.exp(-b[:, :1]))
            item_matrix = np.ascontiguousarray(np.column_stack([e, b[:, 1:]]))

            for q_idx, req_id, u_id, anc_id in rq_list:
                vec = np.concatenate([spectral[q_idx], a[q_idx, 6:]])
                score = item_matrix @ vec + a[q_idx, 5] * (loc == anchor_loc[q_idx])
                ban = blocked.get(u_id, [])
                if ban:
                    score[np.isin(ids, ban + [anc_id])] = -np.inf
                else:
                    score[ids == anc_id] = -np.inf
                k = min(len(score), 200)
                if k == 0:
                    continue
                threshold = np.partition(score, -k)[-k]
                higher = np.flatnonzero(score > threshold)
                tied = np.flatnonzero(score == threshold)[: k - len(higher)]
                ix = np.concatenate([higher, tied])
                ix = ix[np.isfinite(score[ix])]
                if len(ix):
                    rows_q.extend([req_id] * len(ix))
                    rows_i.append(ids[ix].astype(np.int32))
                    rows_s.append(score[ix].astype(np.float32))
                n_done += 1
            if n_done % 5000 < len(rq_list):
                print(f"[r4_official/tower] scored {n_done}/{req.height} ({time.perf_counter() - t0:.1f}s)", flush=True)

    pred = pl.DataFrame(
        {
            Q: pl.Series(rows_q, dtype=pl.String),
            I: pl.Series(np.concatenate(rows_i), dtype=pl.Int32),
            "score": pl.Series(np.concatenate(rows_s), dtype=pl.Float32),
        }
    )
    pred.write_parquet(out_path)
    print(
        f"[r4_official/tower] saved {out_path} rows={pred.height} reqs={pred[Q].n_unique()} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def run_sessions() -> None:
    from growth_sessions import lookup as session_lookup

    t0 = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    out_path = DEST / "sessions.parquet"
    parts_dir = DEST / "sessions_parts"
    if out_path.exists() and parts_dir.exists():
        print("[r4_official/sessions] already exists, skipping.", flush=True)
        return

    # 1. Partition [-14d, 0] events by user_id % 48
    ev_dir = DEST / "session_events"
    if not ev_dir.exists():
        print("[r4_official/sessions] Partitioning [-14d, 0] events...", flush=True)
        with tempfile.TemporaryDirectory(dir=DEST) as temp:
            parts = pl.PartitionBy(temp, key={"part": C(U) % 48}, include_key=False)
            (
                pl.scan_parquet(CACHE / "shards/shard=*/*.parquet")
                .filter(C(TIME).is_between(-14 * DAY, 0))
                .select(
                    U,
                    I,
                    *GROUP,
                    (C(TIME) // 1_000_000).cast(pl.Int32).alias("t"),
                    pl.when(C("event_type") == MESSAGE)
                    .then(3)
                    .when(C("event_type") == "favorite")
                    .then(2)
                    .otherwise(1)
                    .cast(pl.Int8)
                    .alias("kind"),
                )
                .sink_parquet(parts, mkdir=True, compression="lz4", row_group_size=80000)
            )
            Path(temp).rename(ev_dir)
    ev_paths = sorted(ev_dir.glob("part=*/*.parquet"))
    print(f"[r4_official/sessions] {len(ev_paths)} event parts ready ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Prepare official request seeds & active catalog stats
    req = pl.read_parquet(SDIR / "requests.parquet").sort(Q).with_row_index("rid")
    catalog = pl.read_parquet(raw("catalog")).select(I, *GROUP).unique()
    hist = pl.read_parquet(SDIR / "user_history.parquet").join(req, on=[U, *GROUP])
    stats = (
        pl.scan_parquet(CDIR / "item_stats.parquet")
        .select(I, *GROUP, L, "uniq_users_14d", "views_24h", "views_6h", "msgs_14d", "conv_rate", "fresh_score", "recency_hours")
        .join(catalog.lazy(), on=[I, *GROUP], how="semi")
        .collect(engine="streaming")
    )

    # Seeds identical to growth_sessions.py
    s_hist = (
        hist.filter(C(TIME) <= 0)
        .with_columns(
            w=(
                pl.when(C("event_type") == MESSAGE)
                .then(2.5)
                .when(C("event_type") == "favorite")
                .then(1.8)
                .otherwise(1.0)
                * (C(TIME).cast(pl.Float64) / (4 * DAY)).exp()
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
    del s_hist, anc_seeds
    gc.collect()

    # 3. Run neighbor session lookup across all 48 partitions
    parts_dir.mkdir(parents=True, exist_ok=True)
    for k, path in enumerate(ev_paths):
        part_out = parts_dir / f"{k:02d}.parquet"
        if not part_out.exists():
            res = session_lookup(path, seeds, cutoff=0)
            if res is not None and len(res):
                res.write_parquet(part_out)
            else:
                pl.DataFrame(
                    schema={"rid": pl.UInt32, I: pl.Int32, "sess_knn": pl.Float32, "sess_next": pl.Float32, "sess_msg": pl.Float32}
                ).write_parquet(part_out)
        if (k + 1) % 8 == 0:
            print(f"[r4_official/sessions] part {k + 1}/{len(ev_paths)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. Aggregate parts & score top-200 active eligible items per request (matching growth_sessions.py)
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

    # Personalized geography & local popularity (identical to growth_sessions.py)
    anc_loc = req.select("rid", A).join(stats.select(C(I).alias(A), C(L).alias("anc_loc")), on=A, how="left")
    u_loc = (
        hist.join(stats.select(I, L), on=I, how="inner")
        .group_by("rid", L)
        .agg(pl.len().cast(pl.Float32).alias("loc_hits"))
        .with_columns(sess_geo=(C("loc_hits") / (C("loc_hits").sum().over("rid") + 2.0)).cast(pl.Float32))
        .select("rid", L, "sess_geo")
    )
    blocked = pl.read_parquet(SDIR / "blocked.parquet")

    # Join graph candidates with active catalog + request group, exclude anchor & blocked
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
    scored.write_parquet(out_path)
    print(
        f"[r4_official/sessions] saved {out_path} rows={scored.height} reqs={scored[Q].n_unique()} "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tower", "sessions"))
    args = p.parse_args()
    if args.stage == "tower":
        run_tower()
    else:
        run_sessions()


if __name__ == "__main__":
    main()
