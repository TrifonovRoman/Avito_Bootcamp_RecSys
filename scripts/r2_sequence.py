"""Train a candidate-conditioned sequence Transformer on dated history."""

import argparse
import gc
import json
import os

os.environ["POLARS_MAX_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
import polars as pl
import torch
from torch import nn

from recsys.data import DAY, GROUP, HOUR, MESSAGE, ROOT, TIME, raw

ART = ROOT / "artifacts"
OUT = ART / "round2/sequence"
Q, I, U, E = "request_id", "item_id", "user_id", "event_type"
KEYS = [Q, I]
EVENTS = ["view", "favorite", MESSAGE]
GROUP_USER = [U, *GROUP]
STATS = [
    "views_6h",
    "views_24h",
    "views_7d",
    "favs_7d",
    "msgs_24h",
    "msgs_14d",
    "uniq_users_14d",
    "age_hours",
    "recency_hours",
]
WIDTH = 12
MISSING = -(2**31)
SEED = 2027


def log(*args):
    print(*args, flush=True)


def encode_event():
    return pl.col(E).cast(pl.Enum(EVENTS)).to_physical().cast(pl.UInt8) + 1


def date_dir(split):
    if split.startswith("dev"):
        return ROOT / "data/processed" / split
    return ART / "train_splits" / split


def cache_dir(split):
    directory = date_dir(split)
    manifest = json.loads((directory / "manifest.json").read_text())
    cache = ART / "cache" / manifest["signature"]["split"]
    for feature in ("global_svd_emb", "item_stats"):
        meta = json.loads((cache / f"{feature}.meta.json").read_text())
        assert meta["cutoff_us"] == manifest["cutoff_us"]
    return cache, manifest["cutoff_us"]


def vectors(cache, ids):
    with np.load(cache / "global_svd_emb.npz") as f:
        vocabulary = f["item_ids"]
        embeddings = f["embeddings"]
        position = vocabulary.searchsorted(ids).clip(max=len(vocabulary) - 1)
        result = embeddings[position].astype(np.float32)
        result[vocabulary[position] != ids] = 0
        return result


class Pairs:
    def __init__(
        self,
        history,
        events,
        ages,
        pair_ids,
        groups,
        cache,
        *,
        aux=None,
        svd_ok=None,
        stats=False,
    ):
        self.groups = groups
        self.aux = aux
        self.events = events
        self.ages = ages
        self.svd_ok = svd_ok
        self.ids = np.union1d(history, pair_ids)
        self.hist = self.ids.searchsorted(history).astype(np.int32)
        self.pairs = self.ids.searchsorted(pair_ids).astype(np.int32).ravel()
        self.emb = vectors(cache, self.ids)
        self.has_emb = np.any(self.emb != 0, axis=1)
        self.stats = np.zeros((len(self.ids), len(STATS)), dtype=np.float32)
        if stats:
            item_stats = (
                pl.scan_parquet(cache / "item_stats.parquet")
                .select(I, *STATS)
                .join(pl.DataFrame({I: self.ids}).lazy(), on=I, how="semi")
                .collect(engine="streaming")
            )
            self.stats[self.ids.searchsorted(item_stats[I].to_numpy())] = (
                np.log1p(item_stats.select(STATS).fill_null(0).to_numpy().clip(min=0))
                / 3
            )

    def features(self, q, candidate):
        recent = self.hist[q]
        candidate = self.pairs[candidate]
        types = self.events[q]
        valid = types > 0
        # Both vectors come from one dated basis, so the dot product is
        # invariant to a shared orthogonal change of axes across snapshots.
        similarity = np.einsum("nkd,nd->nk", self.emb[recent], self.emb[candidate])
        known = self.has_emb[recent] & self.has_emb[candidate, None] & valid
        if self.svd_ok is not None:
            known &= self.svd_ok[q, None]
            similarity *= known
        same = recent == candidate[:, None]
        tokens = np.stack(
            (similarity, known, same, self.ages[q], types == 1, types == 2, types == 3),
            axis=-1,
        ).astype(np.float32)
        return tuple(
            torch.from_numpy(x) for x in (tokens, valid, self.stats[candidate])
        )


class SequenceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(7, 24)
        self.position = nn.Embedding(WIDTH, 24)
        self.layer = nn.TransformerEncoderLayer(
            d_model=24, nhead=2, dim_feedforward=48, dropout=0.05, batch_first=True
        )
        self.score = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Linear(32, 1))
        self.item = nn.Sequential(
            nn.Linear(len(STATS), 16), nn.GELU(), nn.Linear(16, 1)
        )
        self.action = nn.Linear(48, len(EVENTS))
        self.register_buffer("positions", torch.arange(WIDTH))

    def forward(self, tokens, valid, stats):
        hidden = self.layer(
            self.project(tokens) + self.position(self.positions),
            src_key_padding_mask=~valid,
        )
        pooled = (hidden * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        features = torch.cat([hidden[:, 0], pooled], dim=1)
        return (self.score(features) + self.item(stats)).squeeze(-1), self.action(
            features
        )


def sample_pretrain(rng, max_rows):
    cutoff = -10 * DAY
    frame = (
        pl.scan_parquet(raw("history"))
        .filter((pl.col(TIME) <= cutoff) & (pl.col(U).hash(seed=SEED) % 16 == 0))
        .select(*GROUP_USER, I, TIME, encode_event().alias(E))
        .drop_nulls()
        .collect(engine="streaming")
        .sort([*GROUP_USER, TIME, I, E])
        .with_columns(g=pl.struct(GROUP_USER).rle_id(), idx=pl.int_range(pl.len()))
    )
    log(
        "pretrain events",
        len(frame),
        "days",
        frame[TIME].min() / DAY,
        frame[TIME].max() / DAY,
    )
    group = frame["g"].to_numpy()
    time = frame[TIME].to_numpy()
    inventory = frame.select(*GROUP, TIME, I, "idx").sort([*GROUP, TIME, I, "idx"])
    inventory_group = inventory.select(pl.struct(GROUP).rle_id()).to_series().to_numpy()
    inventory_time = inventory[TIME].to_numpy()
    positions = np.empty(len(frame), dtype=np.int32)
    positions[inventory["idx"].to_numpy()] = np.arange(len(frame), dtype=np.int32)
    inventory_id = inventory[I].to_numpy()
    eligible = np.flatnonzero((group[1:] == group[:-1]) & (time[1:] > time[:-1])) + 1
    events = frame[E].to_numpy()
    buckets = []
    for event, share in [(1, 0.6), (2, 0.2), (3, 0.2)]:
        choices = eligible[events[eligible] == event]
        buckets.append(
            rng.choice(
                choices, size=min(len(choices), int(max_rows * share)), replace=False
            )
        )
    selected = np.concatenate(buckets)
    rng.shuffle(selected)
    items = frame[I].to_numpy()
    seq = (selected[:, None] - np.arange(1, WIDTH + 1)).clip(min=0)
    valid = (group[seq] == group[selected, None]) & (time[seq] < time[selected, None])
    ages = (np.log1p((time[selected, None] - time[seq]).clip(min=0) / HOUR) / 4).astype(
        np.float32
    )
    history = np.where(valid, items[seq], MISSING)
    types = np.where(valid, events[seq], 0)
    positives = items[selected]
    loc = positions[selected]
    offsets = np.minimum(rng.geometric(0.015, size=(len(selected), 6)), 2048)
    negative_positions = (loc[:, None] - offsets).clip(min=0)
    negatives = inventory_id[negative_positions]
    usable = (
        (inventory_group[negative_positions] == inventory_group[loc, None])
        & (inventory_time[negative_positions] < time[selected, None])
        & (negatives != positives[:, None])
    )
    # A previously visited alternative makes the loss learn more than an
    # unconditional preference for a repeat. Skip it if there is no alternative.
    alternative = valid & (history != positives[:, None])
    alternative_idx = alternative.argmax(axis=1)
    negatives[:, 0] = history[np.arange(len(history)), alternative_idx]
    usable[:, 0] = alternative.any(axis=1)
    keep = usable.any(axis=1)
    candidates = np.column_stack((positives, negatives))
    groups = np.column_stack((np.ones(len(selected), dtype=bool), usable))
    log(
        "pretrain target types",
        np.bincount(events[selected[keep]], minlength=4).tolist(),
    )
    cache, reference_cut = cache_dir("train_m14")
    return Pairs(
        history[keep],
        types[keep],
        ages[keep],
        candidates[keep],
        groups[keep],
        cache,
        aux=events[selected[keep]] - 1,
        # Early transitions still contribute action, item-match and timing features.
        svd_ok=time[selected[keep]] > reference_cut,
    )


def dated_context(directory, requests, cutoff):
    history = (
        pl.scan_parquet(directory / "user_history.parquet")
        .filter(pl.col(TIME) <= cutoff)
        .join(requests.lazy().select("q", *GROUP_USER), on=GROUP_USER)
        .select("q", I, TIME, encode_event().alias(E))
        .collect(engine="streaming")
        .sort(["q", TIME, I, E], descending=[False, True, False, False])
        .with_columns(slot=pl.col(I).cum_count().over("q") - 1)
        .filter(pl.col("slot") < WIDTH)
    )
    q, slot = (history[c].to_numpy() for c in ("q", "slot"))
    shape = (len(requests), WIDTH)
    items = np.full(shape, MISSING, dtype=np.int32)
    event = np.zeros(shape, dtype=np.uint8)
    ages = np.zeros(shape, dtype=np.float32)
    items[q, slot] = history[I].to_numpy()
    event[q, slot] = history[E].to_numpy()
    ages[q, slot] = np.log1p((cutoff - history[TIME].to_numpy()) / HOUR) / 4
    assert np.all(event[:, 0] > 0)
    return items, event, ages


def dated_pairs(split, rng, train):
    directory = date_dir(split)
    targets = pl.read_parquet(directory / "targets.parquet").select(KEYS).unique()
    requests = (
        pl.read_parquet(directory / "requests.parquet")
        .join(targets.select(Q), on=Q, how="semi")
        .sort(Q)
        .with_row_index("q")
    )
    cache, cutoff = cache_dir(split)
    source = (
        ART
        / ("ltr_cache" if train or split == "val_m9" else "growth/union")
        / f"{split}.parquet"
    )
    pool = (
        pl.scan_parquet(source)
        .select(KEYS)
        .join(requests.lazy().select(Q, "q"), on=Q)
        .collect(engine="streaming")
        .sort(["q", I])
    )
    assert pool.select(KEYS).n_unique() == len(pool)
    items, events, ages = dated_context(directory, requests, cutoff)
    if not train:
        data = Pairs(items, events, ages, pool[I].to_numpy(), None, cache, stats=True)
        log(split, "candidate SVD coverage", float(data.has_emb[data.pairs].mean()))
        return data, pool, targets
    negatives = (
        pool.join(targets, on=KEYS, how="anti").group_by("q").agg(pl.col(I).sort())
    )
    positives = targets.join(requests.select(Q, "q"), on=Q).sort(["q", I])
    by_query = dict(negatives.iter_rows())
    q = []
    candidates = []
    masks = []
    for positive, row in positives.select(I, "q").iter_rows():
        available = by_query.get(row)
        if not available:
            continue
        count = min(len(available), 8)
        sample = rng.choice(available, size=count, replace=False).tolist()
        q.append(row)
        candidates.append([positive, *sample, *([MISSING] * (8 - count))])
        masks.append([True] * (count + 1) + [False] * (8 - count))
    log(split, "train contacts", len(q))
    return Pairs(
        items[q],
        events[q],
        ages[q],
        np.array(candidates, dtype=np.int32),
        np.array(masks),
        cache,
        stats=True,
    )


def train_epoch(model, datasets, optimizer, rng):
    model.train()
    batches = [
        (data, indexes)
        for data in datasets
        for indexes in np.array_split(
            rng.permutation(len(data.groups)), (len(data.groups) + 95) // 96
        )
    ]
    rng.shuffle(batches)
    losses = []
    for data, indexes in batches:
        width = data.groups.shape[1]
        pair_ids = (indexes[:, None] * width + np.arange(width)).ravel()
        features = data.features(np.repeat(indexes, width), pair_ids)
        score, action = model(*features)
        logits = score.view(-1, width).masked_fill(
            ~torch.from_numpy(data.groups[indexes]), -1e4
        )
        loss = nn.functional.cross_entropy(
            logits, torch.zeros(len(indexes), dtype=torch.long)
        )
        if data.aux is not None:
            loss = loss + 0.15 * nn.functional.cross_entropy(
                action[::width], torch.from_numpy(data.aux[indexes].astype(np.int64))
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def metrics(pool, targets):
    order = pool.sort([Q, "score", I], descending=[False, True, False]).with_columns(
        rank=pl.col(I).cum_count().over(Q)
    )
    hits = targets.join(order.select(*KEYS, "rank"), on=KEYS, how="left")
    rank = pl.col("rank").fill_null(999999)
    per_query = hits.group_by(Q).agg(
        dcg=pl.when(rank <= 10).then(1 / (rank + 1).log(2)).otherwise(0).sum(),
        recall=(rank <= 100).mean(),
        count=pl.len(),
    )
    ideal = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
    return {
        "ndcg_at_10": float(
            np.mean(
                per_query["dcg"].to_numpy()
                / ideal[per_query["count"].to_numpy().clip(max=10)]
            )
        ),
        "recall_at_100": per_query["recall"].mean(),
        "positive_requests": len(per_query),
        "scored_requests": pool[Q].n_unique(),
        "pairs": len(pool),
        "target_pairs_in_pool": hits["rank"].is_not_null().sum(),
        "target_pairs": len(hits),
    }


def predict(model, rng, splits, report_name):
    model.eval()
    report = {}
    with torch.inference_mode():
        for split in splits:
            data, pool, targets = dated_pairs(split, rng, False)
            q = pool["q"].to_numpy()
            scores = np.empty(len(pool), dtype=np.float32)
            for start in range(0, len(pool), 1024):
                indexes = np.arange(start, min(start + 1024, len(pool)))
                score, _ = model(*data.features(q[indexes], indexes))
                scores[indexes] = score.numpy()
            assert np.isfinite(scores).all()
            result = pool.select(KEYS).with_columns(score=pl.Series(scores))
            result.write_parquet(OUT / f"{split}.parquet")
            report[split] = metrics(result, targets)
            log(split, report[split])
    (OUT / report_name).write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain-rows", type=int, default=65000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--score-val", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    model = SequenceModel()
    if args.score_val:
        model.load_state_dict(torch.load(OUT / "model.pt", weights_only=True))
        predict(model, rng, ("val_m9",), "val_metrics.json")
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    pretrain = sample_pretrain(rng, args.pretrain_rows)
    log("pretrain loss", train_epoch(model, [pretrain], optimizer, rng))
    del pretrain
    gc.collect()

    datasets = [dated_pairs(f"train_m{day}", rng, True) for day in (14, 13, 12, 11, 10)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0009)
    for epoch in range(args.epochs):
        log("contact epoch", epoch + 1, train_epoch(model, datasets, optimizer, rng))
    del datasets
    gc.collect()
    torch.save(model.state_dict(), OUT / "model.pt")
    predict(model, rng, ("dev1", "dev2"), "metrics.json")


if __name__ == "__main__":
    main()
