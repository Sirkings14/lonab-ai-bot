"""
Payout storage.  Turns the "RESULTATS DES COURSES / GAINS EN F CFA" block of the LONAB Journal
into rows of payouts_db.csv, so any strategy can be scored on what it would really have PAID,
not only on whether it hit.

    python payouts.py --file journal.pdf            # parse one Journal PDF
    python payouts.py --text-file block.txt         # parse pasted text
    python payouts.py --date 27-11-2026             # download that day's Journal and parse it
    python payouts.py --backfill                    # every date in backfilled_dates.txt not yet stored

Each parsed block is CHECKSUMMED. LONAB distributes the whole pool, so for every block:
    main pool   = sum of (payout x winners) over Ordre, Desordre, Bonus and 'Couple venant'
    couple pool = sum of (payout x winners) over Couple Gagnant and Couple Place A/B/C
If a block does not add up exactly, it is stored with checksum_ok = False and should be read by hand.

IMPORTANT - the stake behind each payout:
The Journal prints payouts as F CFA per winning ticket but not the ticket price. Set UNIT_STAKE_F
below to the price of ONE ticket at your counter before using roi_for_ticket(); until then ROI
helpers refuse to run, rather than guess.
"""
import argparse
import os
import re
import sys
import time

import pandas as pd

PAYOUTS_PATH = "payouts_db.csv"
BACKFILLED_DATES_PATH = "backfilled_dates.txt"
UNIT_STAKE_F = None            # <-- fill in: the price in F CFA of one ticket (ask at the counter)

BET_NAMES = {"QUARTE": "QUARTE", "QUARTÉ": "QUARTE", "TIERCE": "TIERCE", "TIERCÉ": "TIERCE",
             "4+1": "4+1", "QUINTE": "QUINTE", "QUINTÉ": "QUINTE", "QUINTE+": "QUINTE", "QUINTÉ+": "QUINTE"}

HEADER_RE = re.compile(
    r'"{1,2}\s*(QUART[EÉ]|TIERC[EÉ]|4\+1|QUINT[EÉ]\+?)\s*"{0,2}\s*DU\s+[A-ZÉÈÛa-zéèû]+\s+(\d{2}/\d{2}/\d{4})',
    re.IGNORECASE)
AMOUNT_RE = r'(\d[\d\s\u00a0\u202f]*?)\s*F'
LINE_RE = lambda label: re.compile(
    rf'{label}\s*:\s*{AMOUNT_RE}\s*(?:\(\s*(\d[\d\s\u00a0\u202f]*?)\s*G\s*\))?', re.IGNORECASE)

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

    m = re.search(r"Arriv[ée]e\s*:\s*([\d\s\-\u2013\u2014]+?)\s*(?:\n|NPO|$)", chunk, re.IGNORECASE)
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


def _paid(rec, fields):
    tot, found = 0, False
    for key, _ in fields:
        f, g = rec.get(f"{key}_f"), rec.get(f"{key}_winners")
        if f is not None and g is not None:
            tot += f * g
            found = True
    return tot if found else None


def checksum(rec):
    """Does payout x winners add up exactly to the pool LONAB says it shared?"""
    paid_main, paid_couple = _paid(rec, MAIN_FIELDS), _paid(rec, COUPLE_FIELDS)
    ok_main = (rec["pool_main_f"] is not None and paid_main is not None and paid_main == rec["pool_main_f"])
    ok_couple = (rec["pool_couple_f"] is None or
                 (paid_couple is not None and paid_couple == rec["pool_couple_f"]))
    return {"paid_main_f": paid_main, "paid_couple_f": paid_couple,
            "checksum_ok": bool(ok_main and ok_couple)}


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
    new = pd.DataFrame(records)
    if not base.empty:
        have = set(zip(base["race_date"], base["bet"]))
        new = new[[(d, b) not in have for d, b in zip(new["race_date"], new["bet"])]]
    if new.empty:
        return 0
    out = pd.concat([base, new], ignore_index=True)
    out["_d"] = pd.to_datetime(out["race_date"], format="%d-%m-%Y", errors="coerce")
    out.sort_values("_d").drop(columns="_d").to_csv(path, index=False)
    return len(new)


def journal_url_for(date_str, headers):
    """Find the Journal PDF whose programme date is date_str (dd-mm-yyyy) on the LONAB listing page."""
    import requests
    from bs4 import BeautifulSoup
    page = requests.get("https://lonab.bf/programme-pmub", headers=headers, timeout=45)
    soup = BeautifulSoup(page.text, "html.parser")
    for a in soup.find_all("a", href=True):
        h = a["href"]
        if h.lower().endswith(".pdf") and "JH_PMU" in h.upper() and date_str in h:
            return requests.compat.urljoin("https://lonab.bf/programme-pmub", h)
    return None


def fetch_and_parse(date_str):
    import requests
    headers = {"User-Agent": "Mozilla/5.0"}
    url = journal_url_for(date_str, headers)
    if not url:
        return []
    r = requests.get(url, headers=headers, timeout=45)
    if not r.content.startswith(b"%PDF"):
        return []
    tmp = "tmp_journal.pdf"
    with open(tmp, "wb") as f:
        f.write(r.content)
    try:
        return parse_journal_text(pdf_text(tmp))
    finally:
        os.remove(tmp)


def roi_for_ticket(bet, race_date, hit, kind="desordre", path=PAYOUTS_PATH):
    """Return (payout_F, roi) of one ticket that hit (hit=True) or missed (False) on that race."""
    if UNIT_STAKE_F is None:
        raise RuntimeError("Set UNIT_STAKE_F in payouts.py to the price of one ticket first.")
    df = load_store(path)
    row = df[(df["race_date"] == race_date) & (df["bet"] == bet)]
    if row.empty:
        raise KeyError(f"No stored payout for {bet} on {race_date}")
    pay = float(row.iloc[0][f"{kind}_f"]) if hit else 0.0
    return pay, pay / UNIT_STAKE_F - 1.0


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
        done = set(load_store()["race_date"]) if not load_store().empty else set()
        for d in dates:
            try:
                got = fetch_and_parse(d)
            except Exception as e:
                print(f"{d}: skipped ({e})")
                continue
            got = [r for r in got if r["race_date"] not in done]
            recs += got
            print(f"{d}: {len(got)} block(s)")
            time.sleep(a.sleep)
    else:
        ap.print_help()
        return

    bad = [r for r in recs if not r["checksum_ok"]]
    added = store(recs)
    print(f"Parsed {len(recs)} block(s), stored {added} new, {len(bad)} failed the checksum.")
    for r in bad:
        print(f"  CHECK BY HAND: {r['bet']} {r['race_date']} (paid {r['paid_main_f']} vs pool {r['pool_main_f']})")


if __name__ == "__main__":
    main()
