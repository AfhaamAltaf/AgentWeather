"""Train, compare and (only if better) replace models:  python scripts/train.py --reason daily"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentweather import train  # noqa: E402
from agentweather.store import get_store  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    a = argparse.ArgumentParser()
    a.add_argument("--reason", default="daily")
    train.run(get_store(), a.parse_args().reason)
