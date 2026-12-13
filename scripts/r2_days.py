"""Two earlier training pools with temporal retrieval scores, never in-sample."""

import argparse
import os

os.environ.setdefault("POLARS_MAX_THREADS", "2")
import polars as pl
from growth_behavior import ART, K, behavior

DAYS = ("train_m11", "train_m10")
ROOT = ART / "round2/days"


def main(stage):
    dest = ROOT / stage
    dest.mkdir(parents=True, exist_ok=True)
    if stage == "tower":
        import growth_tower as gt

        # Last label window closes at -11d, prior to both prediction windows.
        gt.fit_and_score(dest, False, [14, 13, 12], DAYS)
    elif stage == "sessions":
        import growth_sessions as gs

        gs.OUT = dest
        for s in DAYS:
            gs.build(s, first_day=-25)
    else:
        for s in DAYS:
            base = pl.read_parquet(ROOT / f"tower/{s}.parquet", columns=K)
            a = pl.read_parquet(ROOT / f"tower/full_{s}.parquet", columns=K)
            b = pl.read_parquet(ROOT / f"sessions/{s}.parquet", columns=K)
            extra = pl.concat([a, b]).unique().join(base, on=K, how="anti")
            for prefix, keys in [("", base), ("extra_", extra)]:
                behavior(s, keys).write_parquet(dest / f"{prefix}{s}.parquet")
                print(s, prefix, len(keys), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("tower", "sessions", "behavior"))
    main(parser.parse_args().stage)
