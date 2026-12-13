"""Features for offline stacking. No future events or target items in features."""

import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
import json
from pathlib import Path

import polars as pl

from recsys.data import CACHE, GROUP, HOUR, MESSAGE, ROOT, TIME

ART = ROOT / "artifacts"
OUT = ART / "growth"
Q, U, I, E = "request_id", "user_id", "item_id", "event_type"
K = [Q, I]
C = pl.col
SPLITS = ("val_m9", "dev1", "dev2")


def directory(s: str) -> Path:
    if s not in (*SPLITS, "train_m10", "train_m11"):
        raise ValueError(s)
    return (
        ART / "train_splits" if s == "val_m9" or s.startswith("train_") else CACHE
    ) / s


def requests(s):
    d = directory(s)
    return pl.read_parquet(d / "requests.parquet").join(
        pl.read_parquet(d / "targets.parquet").select(Q), on=Q, how="semi"
    )


def item_features(items, t):
    shards = sorted((CACHE / "shards").glob("shard=*"))
    by = items.with_columns(shard=C(I) % len(shards)).partition_by(
        "shard", as_dict=True, include_key=False
    )
    out = []
    for sd in shards:
        subset = by.get((int(sd.name.split("=")[1]),))
        if subset is None:
            continue
        h = (
            pl.scan_parquet(sd / "*.parquet")
            .filter(C(TIME).is_between(t - 7 * 24 * HOUR, t))
            .select(U, I, TIME, E)
            .join(subset.lazy(), on=I, how="semi")
            .collect(engine="streaming")
            .with_columns(age=(t - C(TIME)) / HOUR)
        )
        msg = C(E) == MESSAGE
        fav = C(E) == "favorite"
        a = C("age")
        other = h.group_by(I, U).agg(
            msg.any().alias("sent"),
            fav.any().alias("fav"),
            pl.len().alias("n"),
            a.min().alias("last"),
            a.max().alias("first"),
        )
        reps = other.group_by(I).agg(
            (C("n") > 1).mean().alias("r_repeat"),
            ((C("first") - C("last")) > 1).mean().alias("r_return"),
            (C("sent") & ((C("first") - C("last")) > 1)).sum().alias("delay_cnt"),
            (C("sent") & C("fav")).sum().alias("fav_contacts"),
            (C("first") < 3).sum().alias("new_viewers"),
            (C("last") < 3).sum().alias("active_viewers"),
        )
        out.append(
            h.group_by(I)
            .agg(
                a.filter(msg).min().alias("last_msg"),
                a.filter(fav).min().alias("last_fav"),
                a.min().alias("last_event"),
                a.max().alias("first_week"),
                (a < 0.5).sum().alias("n30m"),
                (a < 3).sum().alias("n3h"),
                (msg & (a < 6)).sum().alias("contacts6"),
                (fav & (a < 6)).sum().alias("fav6"),
                msg.sum().alias("contacts7d"),
                pl.len().alias("events7d"),
                (a / 24).floor().n_unique().alias("active_days"),
                (a % 24 > 18).mean().alias("next_hour_share"),
            )
            .join(reps, on=I)
        )
    return (
        pl.concat(out)
        .with_columns(
            trend=(C("n3h") + 0.5) / (C("events7d") + 8),
            velocity=(C("n30m") + 0.2) / (C("n3h") + 2),
            msg_rate=(C("contacts6") + 0.1) / (C("active_viewers") + 4),
            silence=C("last_event") * (1 + C("events7d")) / (1 + C("first_week")),
            per_day=C("events7d") / C("active_days"),
        )
        .with_columns(pl.exclude(I).cast(pl.Float32))
    )


def behavior(s, keys):
    d = directory(s)
    t = json.loads((d / "manifest.json").read_text())["cutoff_us"]
    req = requests(s)
    h = (
        pl.read_parquet(d / "user_history.parquet")
        .join(req.select(U), on=U, how="semi")
        .filter(C(TIME) <= t)
    )
    msg = C(E) == MESSAGE
    view = C(E) == "view"
    fav = C(E) == "favorite"
    a = h.group_by(U, I, *GROUP).agg(
        C(TIME).filter(view).min().alias("start"),
        C(TIME).filter(msg).min().alias("sent"),
        C(TIME).filter(fav).min().alias("saved"),
        C(TIME).max().alias("end"),
        view.sum().alias("views"),
    )
    delta = (C("sent") - C("start")) / HOUR
    agg = [
        C("sent").is_not_null().sum().alias("contacts"),
        (delta > 1).sum().alias("delayed"),
        (delta > 0.1).sum().alias("slow"),
        (C("sent") > C("saved")).sum().alias("converted"),
        C("saved").is_not_null().sum().alias("saved_cnt"),
        (C("views") > 1).sum().alias("repeat_cnt"),
        pl.len().alias("distinct_items"),
        (C("sent") > t - 6 * HOUR).sum().alias("contacts_now"),
        (C("end") > t - 6 * HOUR).sum().alias("items_now"),
    ]
    ctx = req
    for prefix, g in [("buyer_", [U]), ("intent_", [U, *GROUP])]:
        stats = (
            a.group_by(g)
            .agg(agg)
            .with_columns(
                delayed_share=(C("delayed") + 0.3) / (C("contacts") + 2),
                saved_conversion=(C("converted") + 0.1) / (C("saved_cnt") + 2),
                slow_share=(C("slow") + 0.5) / (C("contacts") + 2),
                burst=C("contacts_now") / (C("items_now") + 1),
            )
        )
        ctx = ctx.join(
            stats.select(*g, pl.exclude(g).cast(pl.Float32).name.prefix(prefix)),
            on=g,
            how="left",
        )
    ui = h.group_by(U, I).agg(
        view.sum().cast(pl.Float32).alias("seen_views"),
        fav.any().cast(pl.Float32).alias("saved_flag"),
        ((t - C(TIME).max()) / HOUR).cast(pl.Float32).alias("seen_age"),
    )
    items = item_features(keys.select(I).unique(), t)
    return (
        keys.join(ctx.drop("anchor_item_id", "anchor_view_offset_us", *GROUP), on=Q)
        .join(ui, on=[U, I], how="left")
        .drop(U)
        .join(items, on=I, how="left")
        .with_columns(seen=C("seen_age").is_not_null().cast(pl.Float32))
    )


def extra_keys(s):
    pools = [
        pl.read_parquet(OUT / f"{folder}/{name}{s}.parquet", columns=K)
        for folder, name in [("sessions", ""), ("tower", "full_")]
    ]
    base = pl.read_parquet(OUT / f"behavior/{s}.parquet", columns=K)
    return pl.concat(pools).unique().join(base, on=K, how="anti")


def expand():
    for s in ("dev1", "dev2", "val_m9"):
        extra = behavior(s, extra_keys(s))
        extra.write_parquet(OUT / f"behavior/extra_{s}.parquet")
        print(s, extra.shape, flush=True)


if __name__ == "__main__":
    dest = OUT / "behavior"
    dest.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        keys = pl.read_parquet(
            ART / f"ltr_preds/setrank_v2/{s}.parquet", columns=K
        ).join(requests(s), on=Q, how="semi")
        frame = behavior(s, keys)
        frame.write_parquet(dest / f"{s}.parquet")
        print(s, frame.shape, flush=True)

    expand()
