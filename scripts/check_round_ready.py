"""Check whether a newly completed EPL GW and all active Top 5 leagues are ready for main.py.

Exit codes:
  0 — READY: all non-postponed matches in the newly completed EPL GW and concurrent
      active Top 5 league rounds have scores published on football-data.co.uk.
  2 — WAIT: round not yet finished, rearranged later, already processed, or scores
      not yet published on football-data.co.uk.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from const import leagues  # noqa: E402
from utils import read_schedule  # noqa: E402

HKT = ZoneInfo("Asia/Hong_Kong")
EPL = "ENG-Premier League"
POSTPONEMENT_GAP = timedelta(days=7)


def main() -> int:
    acc = pd.read_csv(ROOT / "prediction/output/accuracy.csv", index_col=0)
    sched = read_schedule().reset_index()

    epl_latest = pd.to_datetime(acc.loc[EPL, "latest_date"]).date()
    epl_df = sched[sched["league"] == EPL].copy()
    epl_df["match_date"] = epl_df["date"].dt.tz_convert(None).dt.date

    after_epl = epl_df[epl_df["match_date"] > epl_latest].sort_values("date")
    if after_epl.empty:
        print(f"STATUS: WAIT (no EPL matches after accuracy.csv latest_date={epl_latest})")
        return 2

    target_epl_gw = int(after_epl.iloc[0]["week"])
    gw_matches = epl_df[epl_df["week"] == target_epl_gw].sort_values("date")
    median_date = gw_matches["date"].median()
    active_epl = gw_matches[gw_matches["date"] <= median_date + POSTPONEMENT_GAP]
    epl_last_ko = active_epl["date"].max()
    epl_missing = active_epl[active_epl["home_score"].isna()]

    print(f"EPL latest_date in accuracy.csv: {epl_latest}")
    print(
        f"EPL target GW{target_epl_gw}: {len(active_epl)} matches, "
        f"last kickoff {epl_last_ko.astimezone(HKT).strftime('%Y-%m-%d %H:%M HKT')}, "
        f"missing scores: {len(epl_missing)}"
    )
    for _, r in epl_missing.iterrows():
        ko = r["date"].astimezone(HKT).strftime("%Y-%m-%d %H:%M HKT")
        print(f"  PENDING EPL: {r['home_team']} vs {r['away_team']} ({ko})")

    pending_other: list[str] = []
    window_end = epl_last_ko + timedelta(days=1)

    for lg in leagues:
        if lg == EPL:
            continue
        lg_latest = pd.to_datetime(acc.loc[lg, "latest_date"]).date()
        lg_df = sched[sched["league"] == lg].copy()
        lg_df["match_date"] = lg_df["date"].dt.tz_convert(None).dt.date

        in_window = lg_df[
            (lg_df["match_date"] > lg_latest) & (lg_df["date"] <= window_end)
        ]
        if in_window.empty:
            print(f"{lg}: inactive in this window (latest_date={lg_latest})")
            continue

        active_weeks = sorted(int(w) for w in in_window["week"].unique())
        lg_round = lg_df[lg_df["week"].isin(active_weeks)].copy()
        lg_round = lg_round[lg_round["date"] <= window_end + POSTPONEMENT_GAP]
        miss = lg_round[lg_round["home_score"].isna()]
        last_ko = lg_round["date"].max()

        print(
            f"{lg}: GW{active_weeks}, {len(lg_round)} matches, "
            f"last kickoff {last_ko.astimezone(HKT).strftime('%Y-%m-%d %H:%M HKT')}, "
            f"missing scores: {len(miss)}"
        )
        for _, r in miss.iterrows():
            ko = r["date"].astimezone(HKT).strftime("%Y-%m-%d %H:%M HKT")
            pending_other.append(
                f"{lg} GW{int(r['week'])}: {r['home_team']} vs {r['away_team']} ({ko})"
            )

    if len(epl_missing) > 0 or pending_other:
        print("STATUS: WAIT")
        for item in pending_other:
            print(f"  PENDING: {item}")
        return 2

    print("STATUS: READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
