"""Build training data from past dates:  python scripts/backfill.py --days 730"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentweather import config as C, ingest  # noqa: E402
from agentweather.store import get_store  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    a = argparse.ArgumentParser()
    a.add_argument("--days", type=int, default=730)
    raw, feats = ingest.backfill(get_store(), a.parse_args().days)
    print(f"\n{len(feats)} hours of features for {C.CITY}, {feats.index[0]} to {feats.index[-1]}")
    print("\nShare of hours with a real observation:")
    print(feats.filter(like="obs_").notna().mean().round(3).to_string())
