"""Send Telegram notifications for Weekly Forecast Sync runs.

Usage:
  uv run python scripts/notify_telegram.py success
  uv run python scripts/notify_telegram.py failure

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the environment.
Exits 0 silently if either secret is not configured.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def _build_success_message(run_url: str) -> str:
    forecast_path = ROOT / "teams/projection/fixture_forecast.csv"
    gws: list[int] = []
    if forecast_path.is_file():
        with forecast_path.open(newline="", encoding="utf-8") as f:
            gws = [int(r["gameweek"]) for r in csv.DictReader(f)]
    gw_span = f"GW{min(gws)}–GW{max(gws)}" if gws else "updated"

    brier_path = ROOT / "prediction/output/brier.json"
    brier_line = ""
    if brier_path.is_file():
        brier = json.loads(brier_path.read_text(encoding="utf-8"))
        parts = [f"{k}: {v:.4f}" for k, v in sorted(brier.items())]
        brier_line = "Brier — " + " | ".join(parts)

    acc_path = ROOT / "prediction/output/accuracy.csv"
    epl_line = ""
    if acc_path.is_file():
        with acc_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("league") == "ENG-Premier League":
                    epl_line = (
                        f"EPL thru {row['latest_date']} ({row['total_matches']} matches): "
                        f"1X2 {row['correct_outcome']}% | O/U 2.5 {row['correct_2_5']}% | "
                        f"O/U 3.5 {row['correct_3_5']}%"
                    )
                    break

    lines = [
        f"⚽ football-prediction-engine updated ({gw_span})",
        epl_line,
        brier_line,
        f"Run: {run_url}" if run_url else "",
    ]
    return "\n".join(line for line in lines if line)


def _build_failure_message(run_url: str) -> str:
    lines = [
        "🚨 football-prediction-engine sync FAILED",
        "Check the workflow logs for details.",
        f"Run: {run_url}" if run_url else "",
    ]
    return "\n".join(line for line in lines if line)


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in {"success", "failure"}:
        print("Usage: notify_telegram.py <success|failure>", file=sys.stderr)
        return 2

    status = sys.argv[1]
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if not token or not chat_id:
        print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set; skipping notification.")
        return 0

    run_url = (os.environ.get("GITHUB_RUN_URL") or "").strip()
    text = (
        _build_success_message(run_url)
        if status == "success"
        else _build_failure_message(run_url)
    )

    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    resp.raise_for_status()
    print(f"Sent Telegram {status} notification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
