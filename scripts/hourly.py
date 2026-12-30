"""The hourly job: ingest, then run the four agents, then save everything."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentweather import ingest  # noqa: E402
from agentweather.agents import graph  # noqa: E402
from agentweather.store import get_store  # noqa: E402

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    store = get_store()
    try:
        feats, errors = ingest.hourly(store)
        state = graph.run(store, feats, errors)
        print(state["forecast"].round(1).iloc[::4].to_string())
    finally:
        store.flush()      # keep the logs even when a step crashes
