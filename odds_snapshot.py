"""
Odds snapshots: saves the live win odds of the day's LONAB race (the French Quinte+/Quarte/Tierce race)
every few minutes before the close, so the model can see LATE MONEY, which the morning Journal odds cannot show.

    python odds_snapshot.py              # snapshot today's race, append to odds_snapshots.csv
    python odds_snapshot.py --discover   # also save the raw JSON to reports/ so the parser can be checked

IMPORTANT: the endpoint layout below is from public knowledge of the PMU turfinfo JSON feed and has NOT been
tested from the author's sandbox. The first run is therefore a discovery run: if nothing parses, the raw
responses are saved to reports/odds_discovery.json so the parser can be fixed from the real structure.
"""
import argparse
import json
import os
from datetime import datetime, timezone

import pandas as pd
import requests

BASES = ["https://online.turfinfo.api.pmu.fr/rest/client/7", "https://offline.turfinfo.api.pmu.fr/rest/client/7"]
OUT_PATH = "odds_snapshots.csv"
DISCOVERY_PATH = os.path.join("reports", "odds_discovery.json")
BET_PRIORITY = ["QUINTE_PLUS", "QUARTE_PLUS", "TIERCE"]      # LONAB 4+1 = Quinte+, then Quarte, then Tierce
HEADERS = {"User-Agent": "Mozilla/5.0"}


def get_json(path):
    for base in BASES:
        try:
            r = requests.get(f"{base}/{path}", headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r.json()
        except Exception:
            continue
    return None


def find_main_course(programme):
    """(reunion number, course number, bet code, start epoch ms) of the day's best bet race, or None."""
    reunions = (programme or {}).get("programme", {}).get("reunions", [])
    for code in BET_PRIORITY:
        for reu in reunions:
            for c in reu.get("courses", []):
                codes = {p.get("codePari") or p.get("typePari") for p in c.get("paris", [])}
                if code in codes:
                    return reu.get("numOfficiel"), c.get("numOrdre"), code, c.get("heureDepart")
    return None


def parse_participants(data):
    rows = []
    for p in (data or {}).get("participants", []):
        d = p.get("dernierRapportDirect") or {}
        ref = p.get("dernierRapportReference") or {}
        rows.append({"num": p.get("numPmu"), "name": p.get("nom"), "status": p.get("statut"),
                     "odds_live": d.get("rapport"), "odds_ref": ref.get("rapport")})
    return rows


def snapshot(now=None, discover=False):
    now = now or datetime.now(timezone.utc)
    ddmmyyyy = now.strftime("%d%m%Y")
    programme = get_json(f"programme/{ddmmyyyy}")
    raw = {"programme_keys": list(programme.keys()) if isinstance(programme, dict) else None}
    found = find_main_course(programme)
    if not found:
        raw["note"] = "no main course found; programme excerpt follows"
        raw["programme_excerpt"] = json.dumps(programme)[:6000] if programme else None
        _save_discovery(raw)
        return 0
    reu, course, code, start_ms = found
    data = get_json(f"programme/{ddmmyyyy}/R{reu}/C{course}/participants")
    rows = parse_participants(data)
    if discover or not rows:
        raw.update({"found": [reu, course, code, start_ms], "participants_excerpt": json.dumps(data)[:6000] if data else None})
        _save_discovery(raw)
    if not rows:
        return 0
    mins = None if not start_ms else round((start_ms / 1000 - now.timestamp()) / 60, 1)
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    for r in rows:
        r.update({"ts_utc": ts, "race_date": now.strftime("%d-%m-%Y"), "reunion": reu, "course": course,
                  "bet": code, "minutes_to_post": mins})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, mode="a", header=not os.path.exists(OUT_PATH), index=False)
    return len(df)


def _save_discovery(raw):
    os.makedirs(os.path.dirname(DISCOVERY_PATH), exist_ok=True)
    with open(DISCOVERY_PATH, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--discover", action="store_true")
    n = snapshot(discover=ap.parse_args().discover)
    print(f"Saved {n} runner row(s) to {OUT_PATH}" if n else f"Nothing parsed; see {DISCOVERY_PATH}")
