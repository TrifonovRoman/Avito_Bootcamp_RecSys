import argparse
import os

os.environ.setdefault("POLARS_MAX_THREADS", "4")
from recsys.data import CFG
from recsys.splits import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", choices=CFG["cutoff_days"])
    for name in parser.parse_args().splits:
        prepare(name)
