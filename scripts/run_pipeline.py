"""Checkpointed research pipeline. Each completed stage is recorded in CHECKPOINT.json;
re-running skips completed stages unless --force STAGE (or --all).

usage: python scripts/run_pipeline.py [--force funding_carry ...] [--all]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "CHECKPOINT.json"
PY = sys.executable
STAGES = [
    ("download", [PY, "scripts/download_data.py"]),
    ("tests", [PY, "-m", "pytest", "-q", "tests"]),
    ("funding_carry", [PY, "scripts/research_funding_carry.py"]),
    ("cross_funding", [PY, "scripts/research_cross_funding.py"]),
    ("calendar_basis", [PY, "scripts/research_calendar_basis.py"]),
    ("stat_alpha", [PY, "scripts/research_stat_alpha.py"]),
    ("vol_premium", [PY, "scripts/research_vol_premium.py"]),
    ("live_scan", [PY, "scripts/live_scan.py", "--rounds", "30", "--sleep", "20"]),
    ("live_scan_summary", [PY, "scripts/summarize_live_scan.py"]),
    ("paper_tick", [PY, "scripts/paper_trade.py", "--once"]),
    ("summarize", [PY, "scripts/summarize.py"]),
    ("dashboard", [PY, "-m", "qal.dashboard.build"]),
]
ALWAYS = {"paper_tick", "summarize", "dashboard"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    ck = json.loads(CK.read_text()) if CK.exists() else {}
    ck.setdefault("stages", {})
    for name, cmd in STAGES:
        done = ck["stages"].get(name, {}).get("status") == "ok"
        if done and not (a.all or name in a.force or name in ALWAYS):
            print(f"[skip] {name} (completed {ck['stages'][name]['finished']})")
            continue
        print(f"[run ] {name}: {' '.join(cmd[1:])}", flush=True)
        t = time.time()
        r = subprocess.run(cmd, cwd=ROOT)
        ck["stages"][name] = {"status": "ok" if r.returncode == 0 else f"failed({r.returncode})",
                              "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "secs": round(time.time() - t)}
        CK.write_text(json.dumps(ck, indent=1))
        if r.returncode != 0:
            print(f"[FAIL] {name}; fix and re-run (completed stages will be skipped)")
            sys.exit(1)


if __name__ == "__main__":
    main()
