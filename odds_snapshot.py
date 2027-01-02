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
OUT_PATH = "odds_snapshots.csv"          # live odds, one row per runner per snapshot
COURSES_PATH = "courses_info.csv"       # track / race conditions, one row per race
RUNNERS_PATH = "runners_info.csv"       # horse, rider, trainer, draw, weight, equipment: once per runner per race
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


def _g(d, *keys):
    """First present value among several possible key names (feed field names can differ between endpoints)."""
    for k in keys:
        if isinstance(d, dict) and d.get(k) not in (None, ""):
            return d.get(k)
    return None


def parse_participants(data):
    """Runner rows: live odds (changes every snapshot) and static fields (stored once per race)."""
    rows = []
    for p in (data or {}).get("participants", []):
        d = p.get("dernierRapportDirect") or {}
        ref = p.get("dernierRapportReference") or {}
        gains = p.get("gainsParticipant") or {}
        rows.append({
            "num": p.get("numPmu"), "name": p.get("nom"), "status": p.get("statut"),
            "odds_live": d.get("rapport"), "odds_ref": ref.get("rapport"),
            # static: horse, rider, stable, draw, weight, equipment
            "rider": _g(p, "driver", "jockey"), "trainer": p.get("entraineur"), "owner": p.get("proprietaire"),
            "age": p.get("age"), "sex": p.get("sexe"), "breed": p.get("race"), "musique": p.get("musique"),
            "n_races": p.get("nombreCourses"), "n_wins": p.get("nombreVictoires"), "n_places": p.get("nombrePlaces"),
            "career_gains": _g(gains, "gainsCarriere"), "draw": p.get("placeCorde"),
            "weight": _g(p, "handicapPoids", "poidsConditionMonte"), "handicap_value": p.get("handicapValeur"),
            "blinkers": p.get("oeilleres"), "unshod": p.get("deferre"), "first_time": p.get("indicateurInedit"),
        })
    return rows


def parse_course_info(programme, reunion_num, course_num):
    """Track and race conditions of one race: hippodrome, discipline, distance, going, prize money, weather."""
    for reu in (programme or {}).get("programme", {}).get("reunions", []):
        if reu.get("numOfficiel") != reunion_num:
            continue
        hip = reu.get("hippodrome") or {}
        for c in reu.get("courses", []):
            if c.get("numOrdre") == course_num:
                pen = c.get("penetrometre") or {}
                met = reu.get("meteo") or {}
                return {"hippodrome": _g(hip, "libelleCourt", "libelleLong"), "country": reu.get("pays", {}).get("libelle")
                        if isinstance(reu.get("pays"), dict) else None,
                        "discipline": c.get("discipline"), "specialty": reu.get("specialite"),
                        "distance_m": c.get("distance"), "course_name": c.get("libelle"),
                        "track_type": _g(c, "typePiste", "corde"), "going": _g(pen, "intitule"),
                        "going_value": _g(pen, "valeurMesure"), "prize_money": c.get("montantPrix"),
                        "declared_runners": c.get("nombreDeclaresPartants"),
                        "conditions": c.get("conditions"), "temperature": met.get("temperature"),
                        "wind": _g(met, "directionVent", "forceVent")}
    return {}


def _append_once(path, df, keys):
    """Append rows whose key columns are not already in the file."""
    if os.path.exists(path):
        have = pd.read_csv(path, dtype=str)
        seen = set(map(tuple, have[keys].astype(str).values))
        df = df[[tuple(map(str, r)) not in seen for r in df[keys].values]]
    if len(df):
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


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
    rdate = now.strftime("%d-%m-%Y")
    live_cols = ["num", "name", "status", "odds_live", "odds_ref"]
    static_cols = [c for c in rows[0] if c not in ("odds_live", "odds_ref", "status")]
    df = pd.DataFrame(rows)
    snap = df[live_cols].copy()
    snap.insert(0, "ts_utc", ts)
    snap.insert(1, "race_date", rdate)
    snap["reunion"], snap["course"], snap["bet"], snap["minutes_to_post"] = reu, course, code, mins
    snap.to_csv(OUT_PATH, mode="a", header=not os.path.exists(OUT_PATH), index=False)
    run = df[static_cols].copy()
    run.insert(0, "race_date", rdate)
    run["reunion"], run["course"] = reu, course
    _append_once(RUNNERS_PATH, run, ["race_date", "reunion", "course", "num"])
    info = parse_course_info(programme, reu, course)
    info.update({"race_date": rdate, "reunion": reu, "course": course, "bet": code, "post_time_ms": start_ms})
    _append_once(COURSES_PATH, pd.DataFrame([info]), ["race_date", "reunion", "course"])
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
