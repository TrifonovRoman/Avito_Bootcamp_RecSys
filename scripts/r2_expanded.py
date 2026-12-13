"""Train two rankers on the same historical union; evaluate only positive dev requests."""

import os

for name in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import argparse
import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import polars as pl
import torch
from growth_behavior import ART, OUT, SPLITS, C, I, K, Q, U
from growth_tower import F, L, Towers, contexts
from torch import nn

from recsys.data import CACHE

CACHE_OUT = ART / "round2/expanded"
DEST = CACHE_OUT
TREE_TOOL = Path(__file__).with_name("r2_expanded_lgb.py")
SEED = 2027
STATS = [*F, "conv_rate", "fav_rate", "favs_24h", "uniq_users_24h", "fresh_score"]
GRAPH = ["sess_knn", "sess_next", "sess_msg"]
DAYS = ("train_m11", "train_m10")
GROWTH_DAYS = ART / "round2/days"


def source(split):
    return GROWTH_DAYS if split in DAYS else OUT


def directory(split):
    return (CACHE if split.startswith("dev") else ART / "train_splits") / split


def requests(split):
    d = directory(split)
    return pl.read_parquet(d / "requests.parquet").join(
        pl.read_parquet(d / "targets.parquet").select(Q), on=Q, how="semi"
    )


def tower_features(split, frame, req, cut, stats):
    cache = stats.parent
    for name in ("item_stats", "global_svd_emb"):
        assert json.loads((cache / f"{name}.meta.json").read_text())["cutoff_us"] == cut
    data = pl.scan_parquet(stats)
    items = (
        data.select(I, L, *STATS)
        .join(frame.select(I).unique().lazy(), on=I, how="semi")
        .collect(engine="streaming")
        .sort(I)
    )
    anchor = (
        data.select(I, L)
        .join(
            req.lazy().select("anchor_item_id", "q"),
            left_on=I,
            right_on="anchor_item_id",
            how="right",
        )
        .collect()
        .sort("q")[L]
        .fill_null(-1)
        .to_numpy()
    )
    temp = TemporaryDirectory(prefix="r2-emb-")
    with ZipFile(cache / "global_svd_emb.npz") as archive:
        for member in ("item_ids.npy", "embeddings.npy"):
            with (
                archive.open(member) as src,
                open(os.path.join(temp.name, member), "wb") as dst,
            ):
                shutil.copyfileobj(src, dst, length=4 << 20)
    ids = np.load(os.path.join(temp.name, "item_ids.npy"), mmap_mode="r")
    embedding = np.load(os.path.join(temp.name, "embeddings.npy"), mmap_mode="r")
    print(split, "tower file ready", flush=True)

    def lookup(items):
        ix = ids.searchsorted(items).clip(max=len(ids) - 1)
        out = embedding[ix].astype("f")
        out[ids[ix] != items] = 0
        return out

    user, seq = contexts(directory(split), req, cut, lookup)
    model = Towers().eval()
    model.load_state_dict(
        torch.load(source(split) / "tower/model.pt", map_location="cpu")
    )
    outputs = []
    item_ids = items[I].to_numpy()
    all_stats = items.select(STATS).to_numpy().astype("f")
    location = items[L].fill_null(-2).to_numpy()
    with torch.no_grad():
        for chunk in frame.select("q", I).iter_slices(30000):
            q, key = chunk["q"].to_numpy(), chunk[I].to_numpy()
            ix = item_ids.searchsorted(key).clip(max=len(item_ids) - 1)
            assert (item_ids[ix] == key).all()
            emb = lookup(key)
            sim = np.einsum("nd,nkd->nk", emb, seq[q], optimize=False)
            same_loc = location[ix] == anchor[q]
            sim = np.column_stack([sim, same_loc]).astype("f")
            vals = all_stats[ix]
            item = np.column_stack(
                [np.log1p(vals[:, : len(F)]) / 3, np.linalg.norm(emb, axis=1)]
            ).astype("f")
            score = model(
                torch.from_numpy(user[q]), torch.from_numpy(item), torch.from_numpy(sim)
            ).numpy()
            outputs.append(
                pl.DataFrame(
                    np.column_stack([vals, sim, score, user[q, 4]]),
                    schema=STATS
                    + [f"svd_{j}" for j in range(5)]
                    + ["same_location", "tower", "anchor_age"],
                    orient="row",
                )
            )
    temp.cleanup()
    return pl.concat(outputs, rechunk=True)


def assemble(split, sample_training=False):
    manifest = json.loads((directory(split) / "manifest.json").read_text())
    cut = manifest["cutoff_us"]
    stats = ART / "cache" / manifest["signature"]["split"] / "item_stats.parquet"
    req = requests(split).sort(Q).with_row_index("q").with_row_index("rid")
    # Session fragments were constructed with the original request order.
    session_q = requests(split).with_row_index("rid").select(Q, "rid")
    req = req.drop("rid").join(session_q, on=Q, validate="1:1").sort("q")
    root = source(split)
    graph = (
        pl.scan_parquet(root / f"sessions/{split}_parts/*.parquet")
        .group_by("rid", I)
        .agg(C(GRAPH).cast(pl.Float64).sum().cast(pl.Float32))
    )
    pair_cols = [
        "seen_views",
        "saved_flag",
        "seen_age",
        "seen",
        "last_msg",
        "last_fav",
        "last_event",
        "first_week",
        "n30m",
        "n3h",
        "contacts6",
        "fav6",
        "contacts7d",
        "events7d",
        "active_days",
        "r_repeat",
        "r_return",
        "delay_cnt",
        "fav_contacts",
        "new_viewers",
        "active_viewers",
        "trend",
        "velocity",
        "msg_rate",
        "intent_contacts",
        "intent_delayed_share",
        "intent_burst",
        "buyer_delayed_share",
        "buyer_saved_conversion",
    ]
    keys = pl.concat(
        [
            pl.scan_parquet(root / f"behavior/{p}{split}.parquet").select(
                *K, *pair_cols
            )
            for p in ("", "extra_")
        ]
    ).join(req.lazy().select(Q, "q", "rid", U), on=Q)
    if sample_training:
        validation = (
            (C(U).hash(seed=SEED) % 6 == 0) if split == "val_m9" else pl.lit(False)
        )
        positives = (
            pl.scan_parquet(directory(split) / "targets.parquet")
            .select(K)
            .unique()
            .with_columns(keep=pl.lit(True))
        )
        keys = (
            keys.join(positives, on=K, how="left")
            .filter(
                C("keep").fill_null(False)
                | validation
                | (pl.struct(K).hash(seed=SEED + 5) % 8 == 0)
            )
            .drop("keep")
        )
    graph = graph.join(keys.select("rid", I), on=["rid", I], how="semi")
    frame = (
        keys.join(graph, on=["rid", I], how="left")
        .drop("rid")
        .with_columns(C(GRAPH).fill_null(0))
        .sort(K)
        .collect(engine="streaming")
    )
    print(split, "behavior", frame.shape, flush=True)
    gc.collect()
    frame = frame.hstack(tower_features(split, frame, req, cut, stats))
    frame = frame.with_columns(
        graph_affinity=(C("sess_knn") + 2 * C("sess_next") + 3 * C("sess_msg"))
        / (C("uniq_users_14d") + 3).pow(0.4),
        seen_views=C("seen_views").fill_null(0),
        saved_flag=C("saved_flag").fill_null(0),
    )
    print(split, "union", frame.shape, flush=True)
    return frame


def labels(split, frame):
    target = pl.read_parquet(directory(split) / "targets.parquet").select(K).unique()
    return (
        frame.select(K)
        .join(
            target.with_columns(y=pl.lit(1, dtype=pl.UInt8)),
            on=K,
            how="left",
            maintain_order="left",
            validate="1:1",
        )["y"]
        .fill_null(0)
        .to_numpy()
    )


class SetRank(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n, 32), nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.query = nn.Parameter(torch.randn(2, 24) * 0.1)
        self.scorer = nn.Sequential(
            nn.Linear(120, 24), nn.SiLU(), nn.Dropout(0.10), nn.Linear(24, 1)
        )

    def forward(self, x, mask):
        h = self.encoder(x)
        avg = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        peak = h.masked_fill(~mask[..., None], -10000).amax(1)
        attention = (h @ self.query.T).masked_fill(~mask[..., None], -10000).softmax(1)
        summary = (attention.transpose(1, 2) @ h).flatten(1)
        global_ = torch.cat([avg, peak, summary], dim=-1)
        return self.scorer(
            torch.cat([h, global_[:, None].expand(-1, x.shape[1], -1)], dim=-1)
        ).squeeze(-1)


def sizes(frame):
    return frame.group_by(Q, maintain_order=True).len()["len"].to_numpy().astype(int)


def train_set(x, y, group, val_group, excluded_group, out):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net = SetRank(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.004)
    offsets = np.r_[0, np.cumsum(group)]
    q_pos = np.minimum(
        np.searchsorted(offsets[1:], np.flatnonzero(y), side="right"), len(group) - 1
    )
    counts = np.bincount(q_pos, minlength=len(group))
    train = np.flatnonzero(~val_group & ~excluded_group & (counts > 0))
    valid = np.flatnonzero(val_group)
    best, patience = -1.0, 0

    def batch(qs, width, sample):
        ix = offsets[qs, None] + np.arange(width)[None, :]
        mask = ix < offsets[qs + 1, None]
        if sample:
            for j, q in enumerate(qs):
                if group[q] <= width:
                    continue
                lo, hi = offsets[q : q + 2]
                local = y[lo:hi]
                pos = np.flatnonzero(local)
                neg = np.flatnonzero(local == 0)
                if len(pos) < width:
                    idx = np.r_[pos, rng.choice(neg, width - len(pos), replace=False)]
                else:
                    idx = rng.choice(pos, width, replace=False)
                ix[j] = lo + idx
        ix[~mask] = 0
        return (
            torch.from_numpy(x[ix]),
            torch.from_numpy(mask),
            torch.from_numpy(y[ix] * mask),
        )

    for epoch in range(18):
        net.train()
        for qs in np.array_split(rng.permutation(train), 1 + len(train) // 64):
            xx, mask, tgt = batch(qs, 96, True)
            scores = net(xx, mask).masked_fill(~mask, -10000)
            loss = (
                -(scores.log_softmax(1) * tgt)
                .sum(1)
                .div(tgt.sum(1).clamp(min=1))
                .mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            gains = []
            for qs in np.array_split(valid, 1 + len(valid) // 32):
                xx, mask, tgt = batch(qs, int(group[qs].max()), False)
                scores = net(xx, mask).masked_fill(~mask, -10000)
                hit = tgt.gather(
                    1, scores.topk(min(scores.shape[1], 10), dim=1).indices
                ).numpy()
                discount = 1 / np.log2(np.arange(2, hit.shape[1] + 2))
                ideal = np.r_[1, np.cumsum(discount)]
                gains.extend(
                    (hit * discount).sum(1) / ideal[np.minimum(tgt.sum(1).numpy(), 10)]
                )
        ndcg = float(np.mean(gains))
        print("SetRank", epoch + 1, round(ndcg, 6), flush=True)
        if ndcg > best + 1e-5:
            best, patience = ndcg, 0
            torch.save(net.state_dict(), out)
        else:
            patience += 1
            if patience == 4:
                break
    net.load_state_dict(torch.load(out, map_location="cpu"))
    return net.eval()


@torch.no_grad()
def set_predict(net, x, group):
    offsets = np.r_[0, np.cumsum(group)]
    pred = np.empty(len(x), dtype="f")
    for start in range(0, len(group), 32):
        ids = np.arange(start, min(start + 32, len(group)))
        ix = offsets[ids, None] + np.arange(group[ids].max())[None, :]
        mask = ix < offsets[ids + 1, None]
        ix[~mask] = 0
        scores = net(torch.from_numpy(x[ix]), torch.from_numpy(mask)).numpy()
        pred[ix[mask]] = scores[mask]
    return pred


def matrix(frame, names, norm=None):
    values = frame.select(C(names).cast(pl.Float32)).to_numpy(order="c", writable=True)
    if norm is not None:
        np.nan_to_num(values, copy=False, nan=0.0)
        values[:] = np.arcsinh(values)
        values -= norm[0]
        values /= norm[1]
        np.clip(values, -8, 8, out=values)
    return values


def load_training(split):
    path = CACHE_OUT / f"train_{split}.npz"
    if not path.exists():
        frame = assemble(split, sample_training=True)
        features = [c for c in frame.columns if c not in [*K, "q", U]]
        users = frame.group_by(Q, maintain_order=True).agg(C(U).first())[U]
        np.savez(
            path,
            x=matrix(frame, features),
            y=labels(split, frame),
            sizes=sizes(frame),
            user_fold=(users.hash(seed=SEED) % 6 == 0).to_numpy(),
            features=features,
        )
    with np.load(path) as data:
        return tuple(
            data[name] for name in ("x", "y", "sizes", "user_fold", "features")
        )


def main():
    global DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multi", action="store_true")
    multi = parser.parse_args().multi
    if not multi:
        DEST = DEST / "one_day"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    sources = (*DAYS, SPLITS[0]) if multi else (SPLITS[0],)
    if not (DEST / "lightgbm.txt").exists():
        for split in sources:
            load_training(split)
        subprocess.run(
            [
                sys.executable,
                TREE_TOOL,
                "train",
                DEST,
                *[CACHE_OUT / f"train_{split}.npz" for split in sources],
            ],
            check=True,
        )
    loaded = [load_training(split) for split in sources]
    features = loaded[-1][4].tolist()
    for entry in loaded:
        assert entry[4].tolist() == features
    x, y, group = (np.concatenate([row[i] for row in loaded]) for i in range(3))
    valid_group = np.concatenate(
        [np.zeros(len(row[2]), dtype=bool) for row in loaded[:-1]] + [loaded[-1][3]]
    )
    valid = valid_group.repeat(group)
    # All days exclude users assigned to the validation fold.
    excluded_group = np.concatenate(
        [row[3] for row in loaded[:-1]] + [np.zeros(len(loaded[-1][2]), dtype=bool)]
    )
    excluded = excluded_group.repeat(group)
    del loaded
    print(
        "Training",
        len(group),
        int(valid_group.sum()),
        int(y.sum()),
        x.shape,
        flush=True,
    )
    train_mask = ~(valid | excluded)
    np.nan_to_num(x, copy=False, nan=0.0)
    np.arcsinh(x, out=x)
    ref = x[np.flatnonzero(train_mask)[::17]]
    norm = (ref.mean(0), ref.std(0).clip(min=0.10))
    np.savez(DEST / "normalization.npz", mean=norm[0], scale=norm[1], features=features)
    x -= norm[0]
    x /= norm[1]
    np.clip(x, -8, 8, out=x)
    if (DEST / "setrank.pt").exists() and (DEST / "setrank_complete").exists():
        net = SetRank(x.shape[1]).eval()
        net.load_state_dict(torch.load(DEST / "setrank.pt", map_location="cpu"))
    else:
        net = train_set(x, y, group, valid_group, excluded_group, DEST / "setrank.pt")
        (DEST / "setrank_complete").touch()
    del x
    report = {}
    predictions = {}
    for split in SPLITS[1:]:
        frame = assemble(split)
        group = sizes(frame)
        with TemporaryDirectory(prefix="r2-lgb-pred-") as tmp:
            x_path = Path(tmp) / "x.npy"
            out_path = Path(tmp) / "score.npy"
            np.save(x_path, matrix(frame, features))
            subprocess.run(
                [sys.executable, TREE_TOOL, "predict", DEST, x_path, out_path],
                check=True,
            )
            tree_score = np.load(out_path)
        scores = frame.select(K).with_columns(
            lightgbm=pl.Series(tree_score),
            setrank=pl.Series(set_predict(net, matrix(frame, features, norm), group)),
        )
        scores = scores.with_columns(
            [
                (
                    (C(c) - C(c).mean().over(Q)) / (C(c).std(ddof=0).over(Q) + 1e-6)
                ).alias("z_" + c)
                for c in ("lightgbm", "setrank")
            ]
        ).with_columns(score=0.65 * C("z_lightgbm") + 0.35 * C("z_setrank"))
        predictions[split] = (scores, len(frame), len(group))

    from growth_compare import check, evaluate, interval

    for split, (scores, num_pairs, num_queries) in predictions.items():
        check(scores, split)
        baseline = pl.read_parquet(
            ART / f"ltr_preds/setrank_v2/{split}.parquet", columns=K + ["score"]
        )
        baseline = baseline.join(requests(split).select(Q), on=Q, how="semi")
        ref = evaluate(baseline, split, "score")
        results = {}
        for name in ("lightgbm", "setrank", "score"):
            path = f"{split}.parquet" if name == "score" else f"{split}_{name}.parquet"
            output = scores.select(*K, C(name).alias("score"))
            assert (
                output["score"].is_finite().all()
                and not output.select(K).is_duplicated().any()
            )
            output.write_parquet(DEST / path)
            perf = evaluate(output, split, "score")
            delta = perf["ndcg"].to_numpy() - ref["ndcg"].to_numpy()
            best10 = (
                output.sort([Q, "score", I], descending=[False, True, False])
                .group_by(Q)
                .head(10)
            )
            extras = best10.join(baseline.select(K), on=K, how="anti").join(
                pl.read_parquet(directory(split) / "targets.parquet").select(K),
                on=K,
                how="semi",
            )
            results[name] = {
                "ndcg": perf["ndcg"].mean(),
                "r100": perf["r100"].mean(),
                "pool": perf["pool"].mean(),
                "hits": perf["hits"].sum(),
                "extra_hits_at10": len(extras),
                "ci": interval(delta, perf[U].to_numpy()),
            }
        report[split] = {
            "rows": num_pairs,
            "queries": num_queries,
            "baseline": ref["ndcg"].mean(),
            "models": results,
        }
        print(split, report[split], flush=True)
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
