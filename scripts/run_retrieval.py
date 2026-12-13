"""Multi-source retrieval runner compatible with scripts/experiment.py."""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")

import polars as pl

from recsys.data import CFG
from recsys.retrieval import (
    build_or_load_item_stats,
    retrieve_covis,
    retrieve_fresh_pop,
    retrieve_global_embeddings,
    retrieve_graph_cf,
    retrieve_graph_cf_all,
    retrieve_personal_and_seeds,
)


def _rrf_fuse(
    ranked_lists: list[tuple[list[int], float]],
    excl: set[int],
    *,
    k_rrf: float = 15.0,
    depth: int = 100,
) -> list[int]:
    """Reciprocal rank fusion over multiple source candidate lists with weights."""
    scores: dict[int, float] = defaultdict(float)
    for items, weight in ranked_lists:
        if weight <= 0.0 or not items:
            continue
        for rank, it in enumerate(items):
            if it in excl:
                continue
            scores[it] += weight / (k_rrf + rank + 1.0)
    if not scores:
        return []
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:depth]
    return [it for it, _ in ranked]


def _fill_with_fallback(
    primary: list[int],
    fallback: list[int],
    excl: set[int],
    depth: int,
) -> list[int]:
    res: list[int] = []
    seen = set()
    for it in (*primary, *fallback):
        if it in excl or it in seen:
            continue
        seen.add(it)
        res.append(it)
        if len(res) == depth:
            break
    return res


def main() -> None:
    t0 = time.perf_counter()
    split_dir = Path(os.environ["RECSYS_SPLIT"])
    out_path = Path(os.environ["RECSYS_PREDICTIONS"])
    cfg_path = Path(os.environ["RECSYS_CONFIG"])
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    mode = cfg.get("mode", "multi_retrieval_blend")
    depth = int(cfg.get("depth", CFG["retrieval_depth"]))

    req = pl.read_parquet(split_dir / "requests.parquet")
    blocked: dict[int, set[int]] = defaultdict(set)
    for u, it in pl.read_parquet(split_dir / "blocked.parquet").iter_rows():
        blocked[int(u)].add(int(it))

    item_stats = build_or_load_item_stats(split_dir)

    pop_items, _ = retrieve_fresh_pop(
        req,
        item_stats,
        blocked,
        top_k=depth,
        loc_boost=float(cfg.get("loc_boost", 1.5)),
    )

    if mode == "fresh_pop":
        final_ranks = pop_items
    else:
        pers_items, _, seeds = retrieve_personal_and_seeds(
            split_dir, req, item_stats, blocked, top_k=depth
        )

        if mode == "personal_v2":
            final_ranks = [
                _fill_with_fallback(p_its, pop_its, blocked.get(user, set()) | {anchor}, depth)
                for (user, anchor), p_its, pop_its in zip(
                    req.select("user_id", "anchor_item_id").iter_rows(), pers_items, pop_items
                )
            ]

        elif mode == "covis_u2i2i":
            cov_items, _, _ = retrieve_covis(
                split_dir,
                req,
                seeds,
                item_stats,
                blocked,
                top_k=depth,
                w_short=float(cfg.get("w_short", 1.0)),
                w_24h=float(cfg.get("w_24h", 0.6)),
                w_msg=float(cfg.get("w_msg", 1.4)),
            )
            final_ranks = [
                _fill_with_fallback(c_its, pop_its, blocked.get(user, set()) | {anchor}, depth)
                for (user, anchor), c_its, pop_its in zip(
                    req.select("user_id", "anchor_item_id").iter_rows(), cov_items, pop_items
                )
            ]

        elif mode in ("rp3beta", "ease_gfcf"):
            run_rp3 = mode == "rp3beta"
            run_ease = mode == "ease_gfcf"
            rp3_its, _, ease_its, _ = retrieve_graph_cf(
                split_dir,
                req,
                seeds,
                item_stats,
                blocked,
                top_k=depth,
                rp3_alpha=float(cfg.get("rp3_alpha", 1.0)),
                rp3_beta=float(cfg.get("rp3_beta", 0.6)),
                ease_lambda=float(cfg.get("ease_lambda", 200.0)),
                run_rp3=run_rp3,
                run_ease=run_ease,
            )
            g_lists = rp3_its if run_rp3 else ease_its
            final_ranks = [
                _fill_with_fallback(g_its, pop_its, blocked.get(user, set()) | {anchor}, depth)
                for (user, anchor), g_its, pop_its in zip(
                    req.select("user_id", "anchor_item_id").iter_rows(), g_lists, pop_items
                )
            ]

        elif mode in ("rp3_to_msg", "rp3_multihop"):
            res = retrieve_graph_cf_all(
                split_dir,
                req,
                seeds,
                item_stats,
                blocked,
                top_k=depth,
                rp3_alpha=float(cfg.get("rp3_alpha", 1.0)),
                rp3_beta=float(cfg.get("rp3_beta", 0.6)),
                run_rp3=False,
                run_rp3_msg=(mode == "rp3_to_msg"),
                run_rp3_multihop=(mode == "rp3_multihop"),
                run_rp3_anchor=False,
                run_ease=False,
            )
            key = "rp3_msg" if mode == "rp3_to_msg" else "rp3_multihop"
            g_lists = res[key][0]
            final_ranks = [
                _fill_with_fallback(g_its, pop_its, blocked.get(user, set()) | {anchor}, depth)
                for (user, anchor), g_its, pop_its in zip(
                    req.select("user_id", "anchor_item_id").iter_rows(), g_lists, pop_items
                )
            ]

        elif mode == "global_svd_emb":
            emb_its, _, _, _, _ = retrieve_global_embeddings(
                split_dir,
                req,
                item_stats,
                blocked,
                top_k=depth,
                loc_boost=float(cfg.get("loc_boost", 1.15)),
            )
            final_ranks = [
                _fill_with_fallback(e_its, pop_its, blocked.get(user, set()) | {anchor}, depth)
                for (user, anchor), e_its, pop_its in zip(
                    req.select("user_id", "anchor_item_id").iter_rows(), emb_its, pop_items
                )
            ]

        elif mode == "multi_retrieval_blend":
            cov_items, _, _ = retrieve_covis(
                split_dir,
                req,
                seeds,
                item_stats,
                blocked,
                top_k=120,
                w_short=float(cfg.get("w_short", 1.0)),
                w_24h=float(cfg.get("w_24h", 0.6)),
                w_msg=float(cfg.get("w_msg", 1.4)),
            )
            rp3_its, _, ease_its, _ = retrieve_graph_cf(
                split_dir,
                req,
                seeds,
                item_stats,
                blocked,
                top_k=120,
                rp3_alpha=float(cfg.get("rp3_alpha", 1.0)),
                rp3_beta=float(cfg.get("rp3_beta", 0.6)),
                ease_lambda=float(cfg.get("ease_lambda", 200.0)),
                run_rp3=True,
                run_ease=True,
            )

            w_pers = float(cfg.get("w_pers", 3.2))
            w_cov = float(cfg.get("w_cov", 1.4))
            w_rp3 = float(cfg.get("w_rp3", 1.1))
            w_ease = float(cfg.get("w_ease", 0.9))
            w_pop = float(cfg.get("w_pop", 0.4))
            k_rrf = float(cfg.get("k_rrf", 15.0))

            final_ranks = []
            for (user, anchor), p_its, c_its, r_its, e_its, pop_its in zip(
                req.select("user_id", "anchor_item_id").iter_rows(),
                pers_items,
                cov_items,
                rp3_its,
                ease_its,
                pop_items,
            ):
                excl = blocked.get(user, set()) | {anchor}
                fused = _rrf_fuse(
                    [
                        (p_its, w_pers),
                        (c_its, w_cov),
                        (r_its, w_rp3),
                        (e_its, w_ease),
                        (pop_its, w_pop),
                    ],
                    excl,
                    k_rrf=k_rrf,
                    depth=depth,
                )
                final_ranks.append(_fill_with_fallback(fused, pop_its, excl, depth))

        elif mode == "multi_retrieval_v2":
            cov_items, _, _ = retrieve_covis(
                split_dir,
                req,
                seeds,
                item_stats,
                blocked,
                top_k=120,
                w_short=float(cfg.get("w_short", 1.0)),
                w_24h=float(cfg.get("w_24h", 0.6)),
                w_msg=float(cfg.get("w_msg", 1.4)),
            )
            gcf = retrieve_graph_cf_all(
                split_dir,
                req,
                seeds,
                item_stats,
                blocked,
                top_k=120,
                rp3_alpha=float(cfg.get("rp3_alpha", 1.0)),
                rp3_beta=float(cfg.get("rp3_beta", 0.6)),
                ease_lambda=float(cfg.get("ease_lambda", 200.0)),
                run_rp3=True,
                run_rp3_msg=True,
                run_rp3_multihop=True,
                run_rp3_anchor=True,
                run_ease=True,
            )
            emb_its, _, _, _, _ = retrieve_global_embeddings(
                split_dir,
                req,
                item_stats,
                blocked,
                top_k=120,
                loc_boost=float(cfg.get("loc_boost", 1.15)),
            )

            w_pers = float(cfg.get("w_pers", 3.6))
            w_cov = float(cfg.get("w_cov", 1.3))
            w_rp3 = float(cfg.get("w_rp3", 0.9))
            w_rp3_msg = float(cfg.get("w_rp3_msg", 0.9))
            w_rp3_multi = float(cfg.get("w_rp3_multi", 0.5))
            w_rp3_anc = float(cfg.get("w_rp3_anc", 0.5))
            w_ease = float(cfg.get("w_ease", 0.7))
            w_emb = float(cfg.get("w_emb", 0.8))
            w_pop = float(cfg.get("w_pop", 0.35))
            k_rrf = float(cfg.get("k_rrf", 15.0))

            rp3_its = gcf["rp3"][0]
            rp3_msg_its = gcf["rp3_msg"][0]
            rp3_multi_its = gcf["rp3_multihop"][0]
            rp3_anc_its = gcf["rp3_anchor"][0]
            ease_its = gcf["ease"][0]

            final_ranks = []
            for (
                (user, anchor),
                p_its,
                c_its,
                r_its,
                rm_its,
                rmu_its,
                ra_its,
                e_its,
                emb_i,
                pop_its,
            ) in zip(
                req.select("user_id", "anchor_item_id").iter_rows(),
                pers_items,
                cov_items,
                rp3_its,
                rp3_msg_its,
                rp3_multi_its,
                rp3_anc_its,
                ease_its,
                emb_its,
                pop_items,
            ):
                excl = blocked.get(user, set()) | {anchor}
                fused = _rrf_fuse(
                    [
                        (p_its, w_pers),
                        (c_its, w_cov),
                        (r_its, w_rp3),
                        (rm_its, w_rp3_msg),
                        (rmu_its, w_rp3_multi),
                        (ra_its, w_rp3_anc),
                        (e_its, w_ease),
                        (emb_i, w_emb),
                        (pop_its, w_pop),
                    ],
                    excl,
                    k_rrf=k_rrf,
                    depth=depth,
                )
                final_ranks.append(_fill_with_fallback(fused, pop_its, excl, depth))
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

    out_df = req.select("request_id").with_columns(
        pl.Series("item_ids", final_ranks, dtype=pl.List(pl.Int32))
    )
    out_df.write_parquet(out_path)
    print(f"[run_retrieval:{mode}] finished in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
