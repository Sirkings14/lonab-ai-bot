"""
Payout storage: turns LONAB result sheets into rows of payouts_db.csv, so any strategy can be scored on
what it would really have PAID, not only on whether it hit.

Sources (the official sheet wins when both exist):
  official  Res41_dd_mm_yyyy.pdf   "ARR : 8 - 7 - 1 ..." / "ORDRE : 21 615 000 3" / "MAP "4+1" : 160 786 000"
  journal   the "RESULTATS DES COURSES / GAINS EN F CFA" block printed in the Journal

    python payouts.py --backfill                 # every date in backfilled_dates.txt not yet processed
    python payouts.py --date 25-11-2026          # one race date (official sheet, else Journal)
    python payouts.py --official-file Res41.pdf  # parse a local official PDF (or --text-file / --file)

Every block is CHECKSUMMED: the pool LONAB shares equals sum(payout x winners) over the prize lines,
except for rounding (payouts are rounded down to a multiple of 500 F). Blocks that do not add up are stored
with checksum_ok = False and their raw text is saved to reports/failed_payout_blocks.txt.

Ticket prices (confirmed by the player): Tierce 200 F, Quarte 200 F, 4+1 / Quinte 300 F per combination.
Payouts are per ticket of that price. A line in stakes.csv (race_date,bet,unit_stake_f) overrides one race.
"""
import argparse
import itertools
import os
import re
import time

import pandas as pd

PAYOUTS_PATH = "payouts_db.csv"
STAKES_PATH = "stakes.csv"
SEEN_PATH = "payouts_seen_official.txt"
SEEN_VERSION = "# v3"
BACKFILLED_DATES_PATH = "backfilled_dates.txt"
FAILED_BLOCKS_PATH = os.path.join("reports", "failed_payout_blocks.txt")
TICKET_PRICE_BY_BET = {"TIERCE": 200, "QUARTE": 200, "4+1": 300, "QUINTE": 300}
ROUND_STEP_F = 500

FAILED_BLOCKS = []      # (source, bet, race_date, raw text) for blocks that failed the checksum
DISAGREEMENTS = []      # (race_date, bet, field, journal value, official value)

BET_NAMES = {"QUARTE": "QUARTE", "QUARTÉ": "QUARTE", "TIERCE": "TIERCE", "TIERCÉ": "TIERCE",
             "4+1": "4+1", "QUINTE": "QUINTE", "QUINTÉ": "QUINTE", "QUINTE+": "QUINTE", "QUINTÉ+": "QUINTE"}
Q = "[\"'\u201c\u201d\u2018\u2019]"
HEADER_RE = re.compile(
    rf'{Q}{{1,2}}\s*(QUART[EÉ]|TIERC[EÉ]|4\+1|QUINT[EÉ]\+?)\s*{Q}{{0,2}}\s*DU\s+[A-Za-zÀ-ÿ]+\s+(\d{{2}}/\d{{2}}/\d{{4}})(?!\s*:\s*\d)',
    re.IGNORECASE)
AMOUNT_RE = r'(\d[\d\s\u00a0\u202f]*?)\s*F'
LINE_RE = lambda label: re.compile(
    rf'(?<![A-Za-zÀ-ÿ]){label}\s*:\s*{AMOUNT_RE}\s*(?:\(\s*(\d[\d\s\u00a0\u202f]*?)\s*G\s*\))?', re.IGNORECASE)

def sp(word):
    """Regex for a label that the PDF text may have letter-spaced ('O r d r e') or accented either way."""
    return r"\s*".join("[eé]" if c in "eé" else re.escape(c) for c in word.lower())


CP = sp("couplé")
MAIN_FIELDS = [("ordre", sp("ordre")), ("desordre", sp("désordre")), ("bonus", sp("bonus") + r"\.?"),
               ("quarte_venant", sp("quarté") + r"\s+" + sp("venant")),
               ("tierce_venant", sp("tiercé") + r"\s+" + sp("venant")),
               ("couple_venant", CP + r"\s+" + sp("venant"))]
COUPLE_FIELDS = [("couple_gagnant", CP + r"\s+" + sp("gagnant")),
                 ("couple_place_ab", CP + r"\s+" + sp("placé") + r"\s+A\s*=\s*" + sp("placé") + r"\s+B"),
                 ("couple_place_a", CP + r"\s+" + sp("placé") + r"\s+A"),
                 ("couple_place_b", CP + r"\s+" + sp("placé") + r"\s+B"),
                 ("couple_place_c", CP + r"\s+" + sp("placé") + r"\s+C")]
V = r"V(?:[EÉ]NANT|\.)"
OFFICIAL_LABELS = [("ordre", r"ORDRE"), ("desordre", r"D[EÉ]SORDRE"), ("bonus", r"BONUS"),
                   ("quarte_venant", r"QUART[EÉ]\s+" + V), ("tierce_venant", r"TIERC[EÉ]\s+" + V),
                   ("couple_venant", r"COUPL[EÉ]\s+" + V),
                   ("couple_gagnant", r"GAGNANT"), ("couple_place_ab", r"PLACE\s+A\s*=\s*PLACE\s+B"),
                   ("couple_place_a", r"PLACE\s+A"),
                   ("couple_place_b", r"PLACE\s+B"), ("couple_place_c", r"PLACE\s+C")]
MAIN_KEYS = {k for k, _ in MAIN_FIELDS}


def _num(s):
    return int(re.sub(r"[^\d]", "", s)) if s else None


# ----------------------------------------------------------------------------- checksum
def _paid(rec, fields):
    tot, bound, found = 0, 0, False
    for key, _ in fields:
        f, g = rec.get(f"{key}_f"), rec.get(f"{key}_winners")
        if f is not None and g is not None:
            tot += f * g
            bound += g * ROUND_STEP_F
            found = True
    return (tot, bound) if found else (None, None)


def _pool_ok(pool, paid, bound, carried=False):
    """Pool equals payouts (within rounding). If the Ordre went unclaimed its prize is carried over,
    so the pool may then exceed the payouts by any amount."""
    if pool is None or paid is None:
        return False
    return pool - paid >= 0 if carried else 0 <= pool - paid <= bound


def _carried(chunk):
    return bool(re.search(r"^\s*ORDRE\s*:\s*[-\u2013\u2014]", chunk, re.IGNORECASE | re.MULTILINE)
                or re.search(r"REPORT\s+ORD", chunk, re.IGNORECASE))


def checksum(rec):
    paid_main, b_main = _paid(rec, MAIN_FIELDS)
    paid_couple, b_couple = _paid(rec, COUPLE_FIELDS)
    ok_main = _pool_ok(rec["pool_main_f"], paid_main, b_main, rec.get("ordre_unclaimed", False))
    ok_couple = rec["pool_couple_f"] is None or _pool_ok(rec["pool_couple_f"], paid_couple, b_couple)
    gap = None if paid_main is None or rec["pool_main_f"] is None else rec["pool_main_f"] - paid_main
    return {"paid_main_f": paid_main, "paid_couple_f": paid_couple, "gap_main_f": gap,
            "checksum_ok": bool(ok_main and ok_couple)}


def _finish(rec, source, chunk):
    rec["source"] = source
    rec["ordre_unclaimed"] = _carried(chunk)
    rec["pool_communautaire"] = bool(re.search(r"Masse\s+[àa]\s+partager\s+Communautaire", chunk, re.IGNORECASE))
    rec.update(checksum(rec))
    if not rec["checksum_ok"]:
        FAILED_BLOCKS.append((source, rec["bet"], rec["race_date"], chunk[:1500]))
    return rec


def _bet(raw):
    return BET_NAMES.get(raw.upper().replace(" ", ""), raw.upper())


def _arrival(rec, pattern, chunk):
    m = re.search(pattern + r"\s*:\s*(\d{1,2}(?:\s*[-\u2013\u2014]\s*\d{1,2})+)", chunk, re.IGNORECASE)
    nums = re.findall(r"\d{1,2}", m.group(1)) if m else []
    rec["arrival"] = "-".join(a.zfill(2) for a in nums)
    rec["positions"] = len(nums)


# ----------------------------------------------------------------------------- Journal blocks
def parse_blocks(text):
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


def _find_line(chunk, key, label):
    """First matching prize line. An 'Ordre' inside a letter-spaced 'D é s o r d r e' is not the Ordre line."""
    for m in LINE_RE(label).finditer(chunk):
        if key == "ordre" and re.search(r"d\s*[eé]\s*s\s*$", chunk[max(0, m.start() - 8):m.start()], re.IGNORECASE):
            continue
        return m
    return None


def parse_block(bet_raw, date_str, chunk):
    rec = {"race_date": date_str.replace("/", "-"), "bet": _bet(bet_raw)}
    _arrival(rec, r"Arriv[ée]e", chunk)
    for key, label in MAIN_FIELDS + COUPLE_FIELDS:
        mm = _find_line(chunk, key, label)
        rec[f"{key}_f"] = _num(mm.group(1)) if mm else None
        rec[f"{key}_winners"] = _num(mm.group(2)) if mm and mm.group(2) else None
    pools = [_num(p) for p in re.findall(r"Masse\s+[àa]\s+partager\s*:\s*" + AMOUNT_RE, chunk, re.IGNORECASE)]
    rec["pool_main_f"] = pools[0] if len(pools) > 0 else None
    rec["pool_couple_f"] = pools[1] if len(pools) > 1 else None
    return _finish(rec, "journal", chunk)


def parse_journal_text(text):
    return [parse_block(b, d, c) for b, d, c in parse_blocks(text)]


# ----------------------------------------------------------------------------- official sheets
def number_splits(tail):
    """Split one run of digits into (amount, winners). Spaces in the PDF text are unreliable
    ('1 4 500 7 145' means 14 500 and 7 145), so every split of the digit string is a candidate."""
    digits = "".join(re.findall(r"\d+", tail))
    out = []
    for i in range(1, len(digits)):
        a, w = digits[:i], digits[i:]
        if a[0] != "0" and (w[0] != "0" or w == "0"):
            out.append((int(a), int(w)))
    return digits, out


def _resolve(cands, pool):
    """Choose one (amount, winners) per line so the lines add up to the pool; payouts are multiples of 500 F."""
    fields = list(cands)
    if not fields:
        return {}
    lists = [cands[f] for f in fields]
    size = 1
    for l in lists:
        size *= len(l)
    if pool is None or size > 5000:
        return {f: l[0] for f, l in zip(fields, lists)}
    best, best_key = None, None
    for combo in itertools.product(*lists):
        paid = sum((a or 0) * (w or 0) for a, w in combo)
        bound = sum((w or 0) * ROUND_STEP_F for _, w in combo)
        gap = pool - paid
        key = (0 if 0 <= gap <= bound else 1, abs(gap))
        if best_key is None or key < best_key:
            best, best_key = combo, key
    return dict(zip(fields, best))


def _map_amount(chunk, want):
    for m in re.finditer(r"^\s*MAP\s+(.*?)\s*:\s*([\d \u00a0\u202f]+)\s*$", chunk, re.IGNORECASE | re.MULTILINE):
        name = m.group(1).upper()
        kind = "couple" if "COUPLE" in name else "general" if "GENERALE" in name else "main"
        if kind == want:
            return _num(m.group(2))
    return None


def parse_official_block(bet_raw, date_str, chunk):
    rec = {"race_date": date_str.replace("/", "-"), "bet": _bet(bet_raw)}
    _arrival(rec, r"ARR", chunk)
    main_c, couple_c = {}, {}
    for key, label in OFFICIAL_LABELS:
        if key == "ordre" and re.search(r"^\s*ORDRE\s*:\s*[-\u2013\u2014]", chunk, re.IGNORECASE | re.MULTILINE):
            main_c["ordre"] = [(None, 0)]
            continue
        mm = re.search(rf"^\s*{label}\s*:?\s*([\d \u00a0\u202f]+)", chunk, re.IGNORECASE | re.MULTILINE)
        if not mm:
            continue
        digits, splits = number_splits(mm.group(1))
        c = [s for s in splits if s[0] % ROUND_STEP_F == 0] or splits
        if not c and digits and digits[0] != "0":
            c = [(int(digits), None)]
        if c:
            (main_c if key in MAIN_KEYS else couple_c)[key] = c
    rec["pool_main_f"] = _map_amount(chunk, "main")
    rec["pool_couple_f"] = _map_amount(chunk, "couple")
    rec["map_general_f"] = _map_amount(chunk, "general")
    chosen = {**_resolve(main_c, rec["pool_main_f"]), **_resolve(couple_c, rec["pool_couple_f"])}
    for key, _ in MAIN_FIELDS + COUPLE_FIELDS:
        a, w = chosen.get(key, (None, None))
        rec[f"{key}_f"], rec[f"{key}_winners"] = a, w
    return _finish(rec, "official", chunk)


def parse_official_text(text):
    heads = list(HEADER_RE.finditer(text))
    recs = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        recs.append(parse_official_block(h.group(1), h.group(2), text[h.start():end]))
    return recs


def parse_any_text(text):
    return parse_official_text(text) if re.search(r"NOMBRE\s+GAGNANTS", text, re.IGNORECASE) \
        else parse_journal_text(text)


# ----------------------------------------------------------------------------- storage
def pdf_text(path):
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)


def load_store(path=PAYOUTS_PATH):
    return pd.read_csv(path, dtype={"arrival": str}) if os.path.exists(path) else pd.DataFrame()


def best_per_race(records):
    """One record per (race_date, bet): passed checksum first, then official, then has an arrival, then fullest."""
    def score(r):
        filled = sum(v is not None and v == v for v in r.values())
        return (r["checksum_ok"], r.get("source") == "official", r["positions"] > 0, filled)
    best = {}
    for r in records:
        k = (r["race_date"], r["bet"])
        if k not in best or score(r) > score(best[k]):
            best[k] = r
    return list(best.values())


def _rank(r):
    return (bool(r.get("checksum_ok")), r.get("source") == "official", (r.get("positions") or 0) > 0)


def _note_disagreements(old, new):
    for f in ("ordre_f", "ordre_winners", "desordre_f", "desordre_winners", "pool_main_f"):
        a, b = old.get(f), new.get(f)
        if pd.notna(a) and pd.notna(b) and float(a) != float(b):
            DISAGREEMENTS.append((new["race_date"], new["bet"], f, a, b))


def store(records, path=PAYOUTS_PATH):
    """Add new races; an official record replaces a Journal one. Returns how many rows were added or replaced."""
    if not records:
        return 0
    rows = {}
    base = load_store(path)
    if not base.empty:
        if "source" not in base.columns:
            base["source"] = "journal"
        base["source"] = base["source"].fillna("journal")
        rows = {(r["race_date"], r["bet"]): r for r in base.to_dict("records")}
    changed = 0
    for r in best_per_race(records):
        k = (r["race_date"], r["bet"])
        old = rows.get(k)
        if old is None:
            rows[k] = r
            changed += 1
        elif _rank(r) > _rank(old):
            if r.get("source") == "official" and old.get("source") != "official":
                _note_disagreements(old, r)
            rows[k] = r
            changed += 1
    if not changed:
        return 0
    out = pd.DataFrame(list(rows.values()))
    out["_d"] = pd.to_datetime(out["race_date"], format="%d-%m-%Y", errors="coerce")
    out.sort_values("_d").drop(columns="_d").to_csv(path, index=False)
    return changed


# ----------------------------------------------------------------------------- ticket prices and ROI
def load_stakes(path=STAKES_PATH):
    if not os.path.exists(path):
        return pd.DataFrame(columns=["race_date", "bet", "unit_stake_f"])
    return pd.read_csv(path, dtype={"race_date": str, "bet": str})


def stake_for(race_date, bet, path=STAKES_PATH):
    st = load_stakes(path)
    row = st[(st["race_date"] == race_date) & (st["bet"].str.upper() == bet.upper())]
    if not row.empty:
        return float(row.iloc[0]["unit_stake_f"])
    if bet.upper() in TICKET_PRICE_BY_BET:
        return float(TICKET_PRICE_BY_BET[bet.upper()])
    raise KeyError(f"No ticket price for bet '{bet}': add it to TICKET_PRICE_BY_BET or {path}")


def roi_for_ticket(bet, race_date, hit, kind="desordre", path=PAYOUTS_PATH, stakes_path=STAKES_PATH):
    """(payout_F, roi) of one ticket on that race. hit=False means the ticket lost."""
    unit = stake_for(race_date, bet, stakes_path)
    df = load_store(path)
    row = df[(df["race_date"] == race_date) & (df["bet"] == bet)]
    if row.empty:
        raise KeyError(f"No stored payout for {bet} on {race_date}")
    pay = float(row.iloc[0][f"{kind}_f"]) if hit else 0.0
    return pay, pay / unit - 1.0


# ----------------------------------------------------------------------------- fetching
def fetch_official_text(date_str):
    """Text of the official result sheet for that race date (dd-mm-yyyy), or None."""
    import requests
    from datetime import datetime
    from main import results_candidate_urls, find_results_pdf_via_listing   # the repo's working URL logic
    dt = datetime.strptime(date_str, "%d-%m-%Y")
    headers = {"User-Agent": "Mozilla/5.0"}
    urls = list(results_candidate_urls(dt))
    fb = find_results_pdf_via_listing(dt, headers)
    if fb:
        urls.append(fb)
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=30)
        except Exception:
            continue
        if r.status_code == 200 and r.content.startswith(b"%PDF"):
            with open("tmp_official.pdf", "wb") as f:
                f.write(r.content)
            try:
                return pdf_text("tmp_official.pdf")
            finally:
                os.remove("tmp_official.pdf")
    return None


def fetch_and_parse(date_str):
    """Official sheet for that race date PLUS the results block(s) printed in that day's Journal.
    best_per_race / store keep whichever copy passes the checksum. None if neither exists."""
    from datetime import datetime
    recs, found = [], False
    text = fetch_official_text(date_str)
    if text:
        recs += parse_official_text(text)
        found = True
    try:
        from build_historical_dataset import find_program_for_date
        url, jtext = find_program_for_date(datetime.strptime(date_str, "%d-%m-%Y"))
        if jtext:
            recs += parse_journal_text(jtext)
            found = True
    except Exception:
        pass
    return recs if found else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--official-file")
    ap.add_argument("--text-file")
    ap.add_argument("--date")
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=120, help="max new dates per run (keeps the workflow under its time limit)")
    a = ap.parse_args(argv)

    recs = []
    if a.text_file:
        recs = parse_any_text(open(a.text_file, encoding="utf-8").read())
    elif a.file or a.official_file:
        recs = parse_any_text(pdf_text(a.file or a.official_file))
    elif a.date:
        recs = fetch_and_parse(a.date) or []
    elif a.backfill:
        dates = [d.strip() for d in open(BACKFILLED_DATES_PATH) if d.strip()]
        lines = [l.strip() for l in open(SEEN_PATH)] if os.path.exists(SEEN_PATH) else []
        seen = set(lines[1:]) if lines and lines[0] == SEEN_VERSION else set()
        todo = [d for d in dates if d not in seen]
        print(f"{len(todo)} date(s) still to process; doing up to {a.limit} now")
        for d in todo[:a.limit]:
            try:
                got = fetch_and_parse(d)
            except Exception as e:
                print(f"{d}: skipped ({e})")
                continue
            if got is None:
                print(f"{d}: no result sheet found")
                continue
            recs += got
            seen.add(d)
            print(f"{d}: {len(got)} block(s), {sum(1 for r in got if r['source'] == 'official')} official")
            time.sleep(a.sleep)
        left = len([d for d in dates if d not in seen])
        print(f"{left} date(s) left. " + ("Run the workflow again to continue." if left else "Backfill complete."))
        with open(SEEN_PATH, "w") as f:
            f.write(SEEN_VERSION + "\n" + "\n".join(sorted(seen)) + "\n")
    else:
        ap.print_help()
        return

    recs = best_per_race(recs)
    bad = [r for r in recs if not r["checksum_ok"]]
    changed = store(recs)
    print(f"Parsed {len(recs)} race(s), stored/updated {changed}, {len(bad)} failed the checksum.")
    for r in bad[:20]:
        print(f"  CHECK: {r['bet']} {r['race_date']} [{r['source']}] gap {r['gap_main_f']}")
    if DISAGREEMENTS:
        print(f"Official vs Journal disagreements: {len(DISAGREEMENTS)} (first 10)")
        for d in DISAGREEMENTS[:10]:
            print("  ", d)
    if FAILED_BLOCKS:
        os.makedirs(os.path.dirname(FAILED_BLOCKS_PATH), exist_ok=True)
        with open(FAILED_BLOCKS_PATH, "w", encoding="utf-8") as f:
            for src, bet, d, raw in FAILED_BLOCKS[:60]:
                f.write(f"===== {src} {bet} {d} =====\n{raw}\n\n")
        print(f"Raw text of failed blocks saved to {FAILED_BLOCKS_PATH}")


if __name__ == "__main__":
    main()
