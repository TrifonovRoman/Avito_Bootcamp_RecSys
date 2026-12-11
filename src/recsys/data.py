"""Time-safe data access. All offsets are signed microseconds from dataset collection."""

import hashlib
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
CFG = json.loads((ROOT / "configs/validation.json").read_text())
CACHE = ROOT / "data/processed"
HOUR = 3_600_000_000
DAY = 24 * HOUR
TIME = "event_time_offset_us"
GROUP = ["microcat_id", "region_id"]
PAIR = ["user_id", "item_id"]
MESSAGE = "first_text_message"


def raw(name):
    files = list((ROOT / "data/raw").rglob(f"{name}.parquet"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one {name}.parquet, found {len(files)}")
    return files[0]


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def history(split):
    cutoff = CFG["cutoff_days"][split] * DAY
    return pl.scan_parquet(raw("history")).filter(pl.col(TIME) <= cutoff)


def sample_users(modulus):
    return pl.col("user_id").hash(seed=CFG["seed"]) % modulus == 0


def anchors(views):
    # Maximum timestamp, then smallest signed item ID for a tie.
    keys = ["user_id", *GROUP]
    return (
        views.drop_nulls(GROUP)
        .sort([*keys, TIME, "item_id"], descending=[False] * 3 + [True, False])
        .unique(keys, keep="first", maintain_order=True)
        .rename({"item_id": "anchor_item_id", TIME: "anchor_view_offset_us"})
        .with_columns(
            request_id=pl.concat_str("user_id", "anchor_item_id", separator="_")
        )
        .select(
            "request_id", "user_id", "anchor_item_id", "anchor_view_offset_us", *GROUP
        )
    )


def create_shards():
    import tempfile

    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / "shards"
    path = raw("history")
    stamp = {"sha256": fingerprint(path), "n": CFG["history_shards"]}
    if dest.exists():
        if json.loads((dest / "manifest.json").read_text()) != stamp:
            raise ValueError(
                "History cache outdated. Move data/processed/shards aside and rebuild."
            )
        return
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        stage = Path(temp) / "shards"
        part = pl.PartitionBy(
            stage, key={"shard": pl.col("item_id") % stamp["n"]}, include_key=False
        )
        pl.scan_parquet(path).with_columns(
            pl.col("event_type").cast(pl.Enum(["view", "favorite", MESSAGE]))
        ).sink_parquet(part, mkdir=True, compression="lz4", row_group_size=100_000)
        (stage / "manifest.json").write_text(json.dumps(stamp))
        stage.rename(dest)
