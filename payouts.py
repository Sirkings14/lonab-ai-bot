"""
Payout storage.  Turns the "RESULTATS DES COURSES / GAINS EN F CFA" block of the LONAB Journal
into rows of payouts_db.csv, so any strategy can be scored on what it would really have PAID,
not only on whether it hit.

    python payouts.py --file journal.pdf            # parse one Journal PDF
    python payouts.py --text-file block.txt         # parse pasted text
    python payouts.py --date 27-11-2026             # download that day's Journal and parse it
    python payouts.py --backfill                    # every Journal date in backfilled_dates.txt not yet processed

Each parsed block is CHECKSUMMED. LONAB distributes the whole pool, so for every block:
    main pool   = sum of (payout x winners) over Ordre, Desordre, Bonus and 'Couple venant'
    couple pool = sum of (payout x winners) over Couple Gagnant and Couple Place A/B/C
If a block does not add up exactly, it is stored with checksum_ok = False and should be read by hand.

IMPORTANT - the stake behind each payout:
The Journal prints payouts as F CFA per winning ticket but not the ticket price. The price depends on
the bet of the day (confirmed by the player): Tierce (3 horses) 200 F, Quarte (4) 200 F, 4+1 / Quinte (5)
300 F. That table is TICKET_PRICE_BY_BET below. If LONAB ever changes a price on a given day, put a line in
stakes.csv (columns: race_date,bet,unit_stake_f); a line there overrides the table for that race only.
roi_for_ticket() refuses to run for a bet it has no price for, rather than guess.
"""
import argparse
import os
import re
import sys
import time

import pandas as pd

PAYOUTS_PATH = "payouts_db.csv"
STAKES_PATH = "stakes.csv"
# Price in F CFA of ONE ticket (one combination), by bet type.
TICKET_PRICE_BY_BET = {"TIERCE": 200, "QUARTE": 200, "4+1": 300, "QUINTE": 300}
SEEN_JOURNALS_PATH = "payouts_seen_journals.txt"
BACKFILLED_DATES_PATH = "backfilled_dates.txt"

BET_NAMES = {"QUARTE": "QUARTE", "QUARTÉ": "QUARTE", "TIERCE": "TIERCE", "TIERCÉ": "TIERCE",
             "4+1": "4+1", "QUINTE": "QUINTE", "QUINTÉ": "QUINTE", "QUINTE+": "QUINTE", "QUINTÉ+": "QUINTE"}

HEADER_RE = re.compile(
    r'"{1,2}\s*(QUART[EÉ]|TIERC[EÉ]|4\+1|QUINT[EÉ]\+?)\s*"{0,2}\s*DU\s+[A-ZÉÈÛa-zéèû]+\s+(\d{2}/\d{2}/\d{4})',
    re.IGNORECASE)
AMOUNT_RE = r'(\d[\d\s\u00a0\u202f]*?)\s*F'
LINE_RE = lambda label: re.compile(
    rf'(?<![A-Za-zÀ-ÿ]){label}\s*:\s*{AMOUNT_RE}\s*(?:\(\s*(\d[\d\s\u00a0\u202f]*?)\s*G\s*\))?', re.IGNORECASE)

MAIN_FIELDS = [("ordre", r"Ordre"), ("desordre", r"D[ée]sordre"), ("bonus", r"Bonus"),
               ("couple_venant", r"Coupl[ée]\s+venant")]
COUPLE_FIELDS = [("couple_gagnant", r"Coupl[ée]\s+Gagnant"), ("couple_place_a", r"Coupl[ée]\s+Plac[ée]\s+A"),
                 ("couple_place_b", r"Coupl[ée]\s+Plac[ée]\s+B"), ("couple_place_c", r"Coupl[ée]\s+Plac[ée]\s+C")]


def _num(s):
    return int(re.sub(r"[^\d]", "", s)) if s else None


def parse_blocks(text):
    """Split Journal text into result blocks, one per 'QUARTE DU JEUDI 12/11/2026'-style header."""
    heads = list(HEADER_RE.finditer(text))
    blocks = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        chunk = text[h.start():end]
        cut = re.search(r"JOURNAL HIPPIQUE|Fond[ée] le|Num[ée]ros client", chunk)
        if cut:
            chunk = chunk[:cut.start()]
        blocks.append((h.group(1), h.group(2), chunk))
    return blocks


def parse_block(bet_raw, date_str, chunk):
    """Parse one block into a flat dict. Missing lines are None."""
    bet = BET_NAMES.get(bet_raw.upper().replace(" ", ""), bet_raw.upper())
    rec = {"race_date": date_str.replace("/", "-"), "bet": bet}

    m = re.search(r"Arriv[ée]e\s*:\s*(\d{1,2}(?:\s*[-\u2013\u2014]\s*\d{1,2})+)", chunk, re.IGNORECASE)
    arrival = re.findall(r"\d{1,2}", m.group(1)) if m else []
    rec["arrival"] = "-".join(a.zfill(2) for a in arrival)
    rec["positions"] = len(arrival)

    for key, label in MAIN_FIELDS + COUPLE_FIELDS:
        mm = LINE_RE(label).search(chunk)
        rec[f"{key}_f"] = _num(mm.group(1)) if mm else None
        rec[f"{key}_winners"] = _num(mm.group(2)) if mm and mm.group(2) else None

    pools = [_num(p) for p in re.findall(r"Masse\s+[àa]\s+partager\s*:\s*" + AMOUNT_RE, chunk, re.IGNORECASE)]
    rec["pool_main_f"] = pools[0] if len(pools) > 0 else None
    rec["pool_couple_f"] = pools[1] if len(pools) > 1 else None
    rec.update(checksum(rec))
    return rec


ROUND_STEP_F = 500      # payouts are rounded down to a multiple of 500 F, so a pool can exceed what was paid


def _paid(rec, fields):
    """(total paid, rounding allowance) over the given payout lines, or (None, None) if none parsed."""
    tot, bound, found = 0, 0, False
    for key, _ in fields:
        f, g = rec.get(f"{key}_f"), rec.get(f"{key}_winners")
        if f is not None and g is not None:
            tot += f * g
            bound += g * ROUND_STEP_F
            found = True
    return (tot, bound) if found else (None, None)


def _pool_ok(pool, paid, bound):
    """Exact match, or the pool exceeds the payouts by no more than rounding can explain."""
    return pool is not None and paid is not None and 0 <= pool - paid <= bound


def checksum(rec):
    """Does payout x winners add up to the pool LONAB says it shared (allowing for rounding)?"""
    paid_main, b_main = _paid(rec, MAIN_FIELDS)
    paid_couple, b_couple = _paid(rec, COUPLE_FIELDS)
    ok_main = _pool_ok(rec["pool_main_f"], paid_main, b_main)
    ok_couple = rec["pool_couple_f"] is None or _pool_ok(rec["pool_couple_f"], paid_couple, b_couple)
    gap_main = None if paid_main is None or rec["pool_main_f"] is None else rec["pool_main_f"] - paid_main
    return {"paid_main_f": paid_main, "paid_couple_f": paid_couple, "gap_main_f": gap_main,
            "checksum_ok": bool(ok_main and ok_couple)}


def best_per_race(records):
    """The Journal text can contain the same block twice (and a copy may parse worse). Keep one per
    (race_date, bet): prefer a block that passed the checksum, then one with an arrival, then the fullest."""
    def score(r):
        filled = sum(v is not None and v == v for v in r.values())
        return (r["checksum_ok"], r["positions"] > 0, filled)
    best = {}
    for r in records:
        k = (r["race_date"], r["bet"])
        if k not in best or score(r) > score(best[k]):
            best[k] = r
    return list(best.values())


def parse_journal_text(text):
    return [parse_block(b, d, c) for b, d, c in parse_blocks(text)]


def pdf_text(path):
    import pdfplumber                               # only needed when reading a PDF
    with pdfplumber.open(path) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)


def load_store(path=PAYOUTS_PATH):
    return pd.read_csv(path, dtype={"arrival": str}) if os.path.exists(path) else pd.DataFrame()


def store(records, path=PAYOUTS_PATH):
    """Append new (race_date, bet) rows only. Returns how many were added."""
    if not records:
        return 0
    base = load_store(path)
    new = pd.DataFrame(best_per_race(records))
    if not base.empty:
        have = set(zip(base["race_date"], base["bet"]))
        new = new[[(d, b) not in have for d, b in zip(new["race_date"], new["bet"])]]
    if new.empty:
        return 0
    out = pd.concat([base, new], ignore_index=True)
    out["_d"] = pd.to_datetime(out["race_date"], format="%d-%m-%Y", errors="coerce")
    out.sort_values("_d").drop(columns="_d").to_csv(path, index=False)
    return len(new)


def fetch_and_parse(date_str):
    """Download the Journal published for date_str (dd-mm-yyyy) with the repo's own finder and parse
    its result block(s). Returns None if no Journal exists for that date, else a (maybe empty) list."""
    from datetime import datetime
    from build_historical_dataset import find_program_for_date      # reuses the working URL logic
    url, text = find_program_for_date(datetime.strptime(date_str, "%d-%m-%Y"))
    if not text:
        return None
    return parse_journal_text(text)


def load_stakes(path=STAKES_PATH):
    if not os.path.exists(path):
        return pd.DataFrame(columns=["race_date", "bet", "unit_stake_f"])
    return pd.read_csv(path, dtype={"race_date": str, "bet": str})


def stake_for(race_date, bet, path=STAKES_PATH):
    """Ticket price for that race: a stakes.csv line for the exact race wins, else the bet-type table."""
    st = load_stakes(path)
    row = st[(st["race_date"] == race_date) & (st["bet"].str.upper() == bet.upper())]
    if not row.empty:
        return float(row.iloc[0]["unit_stake_f"])
    if bet.upper() in TICKET_PRICE_BY_BET:
        return float(TICKET_PRICE_BY_BET[bet.upper()])
    raise KeyError(f"No ticket price for bet '{bet}': add it to TICKET_PRICE_BY_BET or {path}")


def roi_for_ticket(bet, race_date, hit, kind="desordre", path=PAYOUTS_PATH, stakes_path=STAKES_PATH):
    """(payout_F, roi) of one ticket on that race. hit=False means the ticket lost. Uses THAT race's ticket
    price from stakes.csv. Pass kind='ordre' or 'desordre'."""
    unit = stake_for(race_date, bet, stakes_path)
    df = load_store(path)
    row = df[(df["race_date"] == race_date) & (df["bet"] == bet)]
    if row.empty:
        raise KeyError(f"No stored payout for {bet} on {race_date}")
    pay = float(row.iloc[0][f"{kind}_f"]) if hit else 0.0
    return pay, pay / unit - 1.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--text-file")
    ap.add_argument("--date")
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--sleep", type=float, default=1.0)
    a = ap.parse_args(argv)

    recs = []
    if a.text_file:
        recs = parse_journal_text(open(a.text_file, encoding="utf-8").read())
    elif a.file:
        recs = parse_journal_text(pdf_text(a.file))
    elif a.date:
        recs = fetch_and_parse(a.date)
    elif a.backfill:
        dates = [d.strip() for d in open(BACKFILLED_DATES_PATH) if d.strip()]
        seen = set(l.strip() for l in open(SEEN_JOURNALS_PATH)) if os.path.exists(SEEN_JOURNALS_PATH) else set()
        for d in dates:
            if d in seen:
                continue
            try:
                got = fetch_and_parse(d)
            except Exception as e:
                print(f"{d}: skipped ({e})")
                continue
            if got is None:
                print(f"{d}: no Journal found")
                continue
            recs += got
            seen.add(d)
            print(f"{d}: {len(got)} result block(s)")
            time.sleep(a.sleep)
        with open(SEEN_JOURNALS_PATH, "w") as f:
            f.write("\n".join(sorted(seen)) + "\n")
    else:
        ap.print_help()
        return

    recs = best_per_race(recs)
    bad = [r for r in recs if not r["checksum_ok"]]
    added = store(recs)
    print(f"Parsed {len(recs)} race(s), stored {added} new, {len(bad)} failed the checksum.")
    for r in bad:
        print(f"  CHECK BY HAND: {r['bet']} {r['race_date']} (paid {r['paid_main_f']} vs pool {r['pool_main_f']}, gap {r['gap_main_f']})")


if __name__ == "__main__":
    main()
