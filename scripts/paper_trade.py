"""PAPER_TRADING runner. `--once` runs a single tick; `--loop N` ticks every N seconds (Ctrl-C to stop).
State persists in results/paper/, so restarting continues where it left off."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.paper import engine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--once", action="store_true")
ap.add_argument("--loop", type=int, default=0, help="seconds between ticks")
a = ap.parse_args()
if a.once or not a.loop:
    print(engine.tick())
else:
    while True:
        try:
            engine.tick()
        except Exception as e:  # keep the loop alive; error is logged
            engine.log.error(f"tick failed: {e}")
        time.sleep(a.loop)
