"""Save what the trackers said on the day of an FOMC meeting, to data/meetings/<date>.json; the home page measures changes
against that file. Run on the evening of each meeting by .github/workflows/freeze-meeting.yml. Writes nothing on other days,
and never overwrites a meeting already saved. Market-implied rate expectations are deliberately not saved here (the home page
reads their history from the deployed expectations page).

Usage: python scripts/freeze_meeting.py
"""
import json
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
SITE = "https://michaeltkiley.github.io/"
SUMMARIES = ["termprem/summary.json", "fcig/summary.json", "gdpnow-replication/data/summary.json",
             "inflation_forecast/data/summary.json", "resource_utilization/summary.json"]


def meeting_due(meetings, today):
    """The meeting held today or yesterday (a delayed run), if any; later than that the readings are no longer the day's."""
    days = {today.isoformat(), (today - timedelta(days=1)).isoformat()}
    return next((m["date"] for m in meetings if m["date"] in days), None)


def fetch(path):
    with urllib.request.urlopen(SITE + path, timeout=60) as r:
        return json.load(r)


def main():
    meetings = json.loads((ROOT / "data" / "fomc.json").read_text())["meetings"]
    now = datetime.now(ZoneInfo("America/New_York"))
    date = meeting_due(meetings, now.date())
    out = ROOT / "data" / "meetings" / f"{date}.json"
    if date is None or out.exists():
        print("No meeting to save")
        return
    measures, missing = {}, []
    for path in SUMMARIES:
        try:
            measures.update({m["id"]: m["value"] for m in fetch(path)["measures"]})
        except Exception as e:
            missing.append(path)
            print(f"::warning::{path}: {e}")
    if not measures:
        raise SystemExit("No tracker summary could be read")
    out.write_text(json.dumps({"meeting": date, "provenance": "saved " + now.isoformat(timespec="minutes"),
                               "missing": missing, "measures": measures}, indent=1) + "\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
