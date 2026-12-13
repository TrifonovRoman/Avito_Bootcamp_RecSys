"""Estimate horizon contact probability by splitting on the future view label."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

os.environ["POLARS_MAX_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import polars as pl
from growth_compare import evaluate
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from recsys.data import CACHE, DAY, GROUP, HOUR, MESSAGE, ROOT, TIME, raw

ART = ROOT / "artifacts"
DEST = ART / "round2/funnel"
K = ["request_id", "item_id"]
Q, I = K
U = "user_id"
E = "event_type"
C = pl.col
TRAIN = [f"train_m{d}" for d in range(14, 9, -1)]
DEV = ["dev1", "dev2"]
SAMPLE_MODULUS = 10
ITEM_FIELDS = [
    "views_6h",
    "views_24h",
    "views_72h",
    "views_7d",
    "views_14d",
    "favs_24h",
    "favs_7d",
    "favs_14d",
    "msgs_24h",
    "msgs_7d",
    "msgs_14d",
    "uniq_users_24h",
    "uniq_users_14d",
    "recency_hours",
    "age_hours",
    "conv_rate",
    "fav_rate",
    "fresh_score",
]


def keys_for(split):
    path = ART / (
        f"growth/union/{split}.parquet"
        if split in DEV
        else f"ltr_cache_v2/{split}.parquet"
    )
    return pl.scan_parquet(path).select(K)


def labels(keys, requests, targets, cutoff, training):
    future = (
        pl.scan_parquet(raw("history"))
        .filter((C(TIME) > cutoff) & (C(TIME) <= cutoff + DAY) & (C(E) == "view"))
        .select(U, I)
        .join(requests.lazy().select(U).unique(), on=U, how="semi")
        .unique()
        .with_columns(viewed=pl.lit(True))
    )
    table = (
        keys.join(targets.lazy().with_columns(contact=pl.lit(True)), on=K, how="left")
        .join(requests.lazy().select(Q, U), on=Q)
        .join(future, on=[U, I], how="left")
        .drop(U)
        .with_columns(C("viewed", "contact").fill_null(False))
    )
    if training:
        table = table.filter(
            C("viewed")
            | C("contact")
            | (pl.struct(K).hash(seed=2027) % SAMPLE_MODULUS == 0)
        )
    return table.collect(engine="streaming").sort(K)


def embedding_features(candidates, requests, history, cache, cutoff):
    meta = json.loads((cache / "global_svd_emb.meta.json").read_text())
    assert meta["cutoff_us"] == cutoff
    with np.load(cache / "global_svd_emb.npz") as z:
        ids = z["item_ids"]
        vec = z["embeddings"]

    def lookup(items):
        index = np.searchsorted(ids, items).clip(max=len(ids) - 1)
        vectors = vec[index].astype(np.float32)
        vectors[ids[index] != items] = 0
        return vectors

    recent = (
        history.select("q", I, E, TIME)
        .sort(["q", TIME, I, E], descending=[False, True, False, False])
        .group_by("q")
        .head(40)
    )
    vectors = lookup(recent[I].to_numpy())
    q = recent["q"].to_numpy()
    dt = (cutoff - recent[TIME].to_numpy()) / HOUR
    weights = (
        np.exp(-dt / 2),
        np.exp(-dt / 48),
        (recent[E] == "favorite").to_numpy(),
        (recent[E] == MESSAGE).to_numpy(),
    )
    context = [lookup(requests["anchor_item_id"].to_numpy())]
    for weight in weights:
        profile = np.zeros_like(context[0])
        np.add.at(profile, q, vectors * weight[:, None].astype(np.float32))
        context.append(profile)
    for profile in context:
        profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-8)

    blocks = []
    for block in candidates.select("q", I).iter_slices(24000):
        x = lookup(block[I].to_numpy())
        length = np.linalg.norm(x, axis=1)
        x /= np.maximum(length[:, None], 1e-8)
        rows = block["q"].to_numpy()
        blocks.append(
            np.column_stack(
                [
                    length,
                    *[np.einsum("nd,nd->n", x, profile[rows]) for profile in context],
                ]
            )
        )
    names = [
        "embedding_norm",
        "cos_anchor",
        "cos_2h",
        "cos_48h",
        "cos_faves",
        "cos_msgs",
    ]
    return candidates.hstack(pl.DataFrame(np.concatenate(blocks), schema=names))


def features(split):
    training = split in TRAIN
    base = CACHE / split if split in DEV else ART / "train_splits" / split
    manifest = json.loads((base / "manifest.json").read_text())
    cutoff = manifest["cutoff_us"]
    if training:
        assert cutoff + DAY < -8 * DAY
    cache = ART / "cache" / manifest["signature"]["split"]
    targets = pl.read_parquet(base / "targets.parquet").select(K)
    req = (
        pl.read_parquet(base / "requests.parquet")
        .join(targets.select(Q), on=Q, how="semi")
        .sort(Q)
        .with_row_index("q")
    )
    marked = labels(keys_for(split), req, targets, cutoff, training)
    assert marked.select(K).n_unique() == len(marked)
    candidates = marked.select(K).join(
        req.select(Q, "q", U, "anchor_item_id", "anchor_view_offset_us"), on=Q
    )
    hist = (
        pl.scan_parquet(base / "user_history.parquet")
        .filter(C(TIME) <= cutoff)
        .select(U, I, E, TIME, *GROUP)
        .join(req.lazy().select("q", U, *GROUP), on=[U, *GROUP])
        .select("q", I, E, TIME)
        .collect()
    )

    def past_view(hours):
        return ((C(E) == "view") & (C(TIME) > cutoff - hours * HOUR)).sum()

    pair = hist.group_by("q", I).agg(
        (C(E) == "view").sum().alias("pair_views"),
        (C(E) == "favorite").sum().alias("pair_favs"),
        past_view(1).alias("pair_views_1h"),
        past_view(6).alias("pair_views_6h"),
        past_view(24).alias("pair_views_24h"),
        ((cutoff - C(TIME).max()) / HOUR).alias("pair_last_hours"),
        ((cutoff - C(TIME).min()) / HOUR).alias("pair_first_hours"),
        ((cutoff - C(TIME).filter(C(E) == "favorite").max()) / HOUR).alias(
            "pair_fav_hours"
        ),
    )
    group = hist.group_by("q").agg(
        C(I).n_unique().alias("group_items"),
        (C(E) == "view").sum().alias("group_views"),
        (C(E) == "favorite").sum().alias("group_favs"),
        (C(E) == MESSAGE).sum().alias("group_msgs"),
        past_view(1).alias("group_views_1h"),
        past_view(24).alias("group_views_24h"),
    )
    stats_meta = json.loads((cache / "item_stats.meta.json").read_text())
    assert stats_meta["cutoff_us"] == cutoff
    stats = pl.scan_parquet(cache / "item_stats.parquet")
    items = (
        stats.select(I, "location_id", *ITEM_FIELDS)
        .join(candidates.select(I).unique().lazy(), on=I, how="semi")
        .collect(engine="streaming")
    )
    anchor = (
        stats.select(
            C(I).alias("anchor_item_id"),
            C("location_id").alias("anchor_location"),
            C("views_24h").alias("anchor_views"),
        )
        .join(
            req.select("anchor_item_id").unique().lazy(),
            on="anchor_item_id",
            how="semi",
        )
        .collect()
    )
    candidates = (
        candidates.join(items, on=I, how="left")
        .join(anchor, on="anchor_item_id", how="left")
        .join(pair, on=["q", I], how="left")
        .join(group, on="q", how="left")
        .with_columns(
            anchor_hours=(cutoff - C("anchor_view_offset_us")) / HOUR,
            same_location=(C("location_id") == C("anchor_location")),
            seen=C("pair_views").fill_null(0) > 0,
            rel_demand=(C("views_24h") + 1).log() - (C("anchor_views") + 1).log(),
            demand_change=(C("views_6h") + 1) / (C("views_24h") + 4),
        )
    )
    candidates = embedding_features(candidates, req, hist, cache, cutoff)
    table = (
        candidates.drop(
            "q",
            U,
            "anchor_item_id",
            "anchor_view_offset_us",
            "location_id",
            "anchor_location",
        )
        .with_columns(pl.exclude(K).cast(pl.Float32))
        .join(marked, on=K, validate="1:1")
        .sort(K)
    )
    assert len(table) == len(marked)
    return table


def fit(train):
    names = [n for n in train.columns if n not in K + ["viewed", "contact"]]
    view = train["viewed"].to_numpy()
    contact = train["contact"].to_numpy()
    weight = np.where(view | contact, 1, SAMPLE_MODULUS).astype(np.float32)
    all_rows = np.ones(len(train), dtype=bool)
    definitions = {
        "view": (all_rows, view),
        "contact_if_view": (view, contact),
        "contact_if_no_view": (~view, contact),
        "direct": (all_rows, contact),
    }
    matrix = train.select(names).to_numpy(order="c")
    params = {
        "objective": "binary",
        "learning_rate": 0.07,
        "num_leaves": 23,
        "min_data_in_leaf": 80,
        "max_bin": 63,
        "lambda_l2": 3,
        "feature_fraction": 0.85,
        "num_threads": 2,
        "seed": 2027,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    models = {}
    for name, (mask, label) in definitions.items():
        data = lgb.Dataset(
            matrix if mask is all_rows else matrix[mask],
            label=label[mask],
            weight=weight[mask],
            feature_name=names,
        )
        model = lgb.train(params, data, num_boost_round=115)
        model.save_model(DEST / f"{name}.txt")
        models[name] = model
        print("fit", name, mask.sum(), int(label[mask].sum()), flush=True)
    return names, models


def predict(split, names, models):
    table = features(split)
    x = table.select(names).to_numpy(order="c")
    table = (
        table.select(*K, "viewed", "contact")
        .with_columns(
            [
                pl.Series(name, model.predict(x, num_threads=2))
                for name, model in models.items()
            ]
        )
        .with_columns(
            via_view=C("view") * C("contact_if_view"),
            no_view=(1 - C("view")) * C("contact_if_no_view"),
        )
        .with_columns(score=C("via_view") + C("no_view"))
    )
    assert table["score"].is_between(0, 1).all()
    assert len(table) == len(keys_for(split).collect())
    table.select(*K, "score").write_parquet(DEST / f"{split}.parquet")
    return table


def run():
    start = monotonic()
    DEST.mkdir(parents=True, exist_ok=True)
    frames = []
    for split in TRAIN:
        frame = features(split).drop(K)
        print(
            "train",
            split,
            len(frame),
            frame.group_by("viewed", "contact").len(),
            flush=True,
        )
        frames.append(frame)
    train = pl.concat(frames, rechunk=True)
    del frames
    names, models = fit(train)
    del train
    results = {}
    for split in DEV:
        table = predict(split, names, models)
        table.write_parquet(DEST / f"components_{split}.parquet")
        stats = {}
        for col in ["view", "via_view", "no_view", "direct", "score"]:
            perf = evaluate(table, split, col)
            stats[col] = {
                "ndcg10": perf["ndcg"].mean(),
                "recall100": perf["r100"].mean(),
                "hits10": perf["hits"].sum(),
            }
        for pred, target in [
            ("view", "viewed"),
            ("direct", "contact"),
            ("score", "contact"),
        ]:
            stats[pred].update(
                logloss=log_loss(table[target], table[pred]),
                auc=roc_auc_score(table[target], table[pred]),
                ap=average_precision_score(table[target], table[pred]),
                mean_score=table[pred].mean(),
            )
        stats["labels"] = (
            table.group_by("viewed", "contact")
            .len()
            .sort("viewed", "contact")
            .to_dicts()
        )
        results[split] = stats
        print(split, json.dumps(stats), flush=True)
    results["seconds"] = monotonic() - start
    (DEST / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-validation", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEST)
    args = parser.parse_args()
    DEST = args.output_dir
    if args.score_validation:
        models = {
            name: lgb.Booster(model_file=str(DEST / f"{name}.txt"))
            for name in ("view", "contact_if_view", "contact_if_no_view", "direct")
        }
        predictions = predict("val_m9", models["view"].feature_name(), models)
        print(
            "val_m9",
            len(predictions),
            evaluate(predictions, "val_m9", "score")["ndcg"].mean(),
        )
    else:
        run()
