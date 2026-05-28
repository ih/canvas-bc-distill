"""Wrapper that runs build_bc_dataset.py in a loop, sleeping through rate limits.

Usage (pass the same args you'd give build_bc_dataset.py):

    python scripts/run_until_done.py \
        --wm-checkpoint ... --corpus-manifest ... --output ./datasets/bc_red_kong_2k \
        --num-samples 2000 --parallelism 4 ...

On exit code 75 (EX_TEMPFAIL / rate-limited), reads the reset time from
build_summary.json, sleeps until then (plus a small buffer), and re-runs.
On exit code 0 the loop ends. Any other exit code is treated as a fatal error.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


EX_TEMPFAIL = 75
BUFFER_MINUTES = 2

_IANA_RE = re.compile(r"\(([A-Za-z_/]+)\)")
_TIME_RE = re.compile(r"(\d{1,2}):(\d{2})\s*(am|pm)", re.IGNORECASE)


def _parse_reset_datetime(resets_at: str) -> datetime | None:
    tz_match = _IANA_RE.search(resets_at)
    time_match = _TIME_RE.search(resets_at)
    if not tz_match or not time_match:
        return None

    try:
        tz = ZoneInfo(tz_match.group(1))
    except KeyError:
        return None

    hour = int(time_match.group(1))
    minute = int(time_match.group(2))
    ampm = time_match.group(3).lower()
    if ampm == "pm" and hour != 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0

    now = datetime.now(tz)
    reset = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if reset <= now:
        reset += timedelta(days=1)
    return reset


def _find_output_dir(args: list[str]) -> str | None:
    for i, a in enumerate(args):
        if a == "--output" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--output="):
            return a.split("=", 1)[1]
    return None


def main() -> int:
    build_args = sys.argv[1:]
    if not build_args:
        print("Usage: python scripts/run_until_done.py [build_bc_dataset.py args]")
        return 1

    output_dir = _find_output_dir(build_args)
    python = sys.executable
    iteration = 0

    while True:
        iteration += 1
        print(f"\n{'='*60}")
        print(f"  run_until_done: iteration {iteration}")
        print(f"  {datetime.now():%Y-%m-%d %H:%M:%S}")
        print(f"{'='*60}\n")

        result = subprocess.run(
            [python, "scripts/build_bc_dataset.py"] + build_args
        )

        if result.returncode == 0:
            print("\nBuild completed successfully.")
            return 0

        if result.returncode != EX_TEMPFAIL:
            print(f"\nBuild failed with exit code {result.returncode}.")
            return result.returncode

        sleep_seconds = None
        if output_dir:
            summary_path = Path(output_dir) / "build_summary.json"
            if summary_path.exists():
                try:
                    summary = json.loads(summary_path.read_text())
                    resets_at = summary.get("resets_at")
                    if resets_at:
                        reset_dt = _parse_reset_datetime(resets_at)
                        if reset_dt:
                            delta = (reset_dt - datetime.now(reset_dt.tzinfo)).total_seconds()
                            sleep_seconds = max(0, delta) + BUFFER_MINUTES * 60
                            print(
                                f"\nRate-limited. Resets at {resets_at}. "
                                f"Sleeping {sleep_seconds/60:.0f} minutes "
                                f"(until ~{reset_dt + timedelta(minutes=BUFFER_MINUTES):%H:%M})..."
                            )
                except (json.JSONDecodeError, OSError):
                    pass

        if sleep_seconds is None:
            sleep_seconds = 30 * 60
            print(
                f"\nRate-limited but couldn't parse reset time. "
                f"Sleeping {sleep_seconds // 60} minutes as fallback..."
            )

        time.sleep(sleep_seconds)


if __name__ == "__main__":
    sys.exit(main())
