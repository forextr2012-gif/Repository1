"""Core: configuration, operating modes, structured logging, LIVE_TRADING guard."""
from __future__ import annotations

import enum
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "settings.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


CFG = load_config()


class Mode(str, enum.Enum):
    RESEARCH = "RESEARCH"
    BACKTEST = "BACKTEST"
    PAPER_TRADING = "PAPER_TRADING"
    LIVE_TRADING = "LIVE_TRADING"


class LiveTradingDisabled(RuntimeError):
    pass


def assert_mode(mode: Mode) -> Mode:
    """Validate an operating mode. LIVE_TRADING is refused unless three independent
    safeguards are all satisfied -- and even then, this phase ships no order code."""
    mode = Mode(mode)
    if mode is Mode.LIVE_TRADING:
        cfg = load_config()
        ok_cfg = bool(cfg.get("live_trading", {}).get("enabled"))
        ok_env = os.environ.get("QAL_LIVE_AUTHORIZED") == "I_ACCEPT_REAL_LOSSES"
        ok_file = (ROOT / "config" / "LIVE_AUTHORIZATION").exists()
        if not (ok_cfg and ok_env and ok_file):
            raise LiveTradingDisabled(
                "LIVE_TRADING is disabled (config flag / env authorization / signed file missing)."
            )
        raise LiveTradingDisabled("LIVE_TRADING not implemented in the research phase: no order submission code exists.")
    return mode


class JsonFormatter(logging.Formatter):
    def format(self, record):
        d = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "lvl": record.levelname,
            "mod": record.name,
            "msg": record.getMessage(),
        }
        if hasattr(record, "extra"):
            d.update(record.extra)
        return json.dumps(d)


def get_logger(name: str) -> logging.Logger:
    lg = logging.getLogger(name)
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO)
    (ROOT / "logs").mkdir(exist_ok=True)
    fh = logging.FileHandler(ROOT / "logs" / "qal.jsonl")
    fh.setFormatter(JsonFormatter())
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    lg.addHandler(fh)
    lg.addHandler(sh)
    lg.propagate = False
    return lg
