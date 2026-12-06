"""
Data audit for real_history_db.csv.   Run any time:   python data_audit.py

Answers one question before any model is trusted: is the data good enough to learn from,
and what is missing?  Read-only: it never changes the database.  The report is printed and
saved to reports/data_audit.txt.

What it checks
  - how many rows are real, dated races versus undated legacy rows
  - date coverage and gaps
  - result completeness (positions 1-3 present exactly once per race, how many races know 4th/5th)
  - odds sanity (the market's overround, rows that carry real odds)
  - whether horse identity / form history is stored (needed for past-performance features)
  - features that are mostly placeholder values
  - whether the Kingsley-Benter factor scores are stored
"""
import os
import sys

import numpy as np
import pandas as pd

DB_PATH = "real_history_db.csv"
REPORT_PATH = os.path.join("reports", "data_audit.txt")

FEATURES = ["Earnings", "Age", "Shoe_Status", "Driver_Rank", "Trainer_Rank", "Days_Rest",
            "DQ_Rate", "Speed_Index", "Autostart_Pos", "Market_Prob", "Draw", "Weight_KG"]
BENTER_FACTORS = ["Form_Score", "Course_Score", "Confidence_Score", "Shoeing_Score",
                  "Draw_Score", "Jockey_Score", "Surface_Score", "Value_Gap_Score"]
IDENTITY_COLS = ["Horse", "Driver", "Trainer", "Perf", "Odds", "Num"]


def load(path=DB_PATH):
    return pd.read_csv(path)


def split_real(df):
    """Real = has a race date and a known finishing position (>= 0). Everything else is legacy."""
    real_mask = df["Race_Date"].notna() & (df["Finish_Position"] >= 0)
    return df[real_mask].copy(), df[~real_mask].copy()


def add_date(df):
    d = df.copy()
    d["_date"] = pd.to_datetime(d["Race_Date"], format="%d-%m-%Y", errors="coerce")
    return d


def race_table(real):
    """One row per race: runners, how many positions known, whether 1/2/3 are each present once."""
    rows = []
    for rd, g in real.groupby("Race_Date"):
        pos = g["Finish_Position"]
        placed = pos[pos > 0]
        rows.append({
            "Race_Date": rd,
            "runners": len(g),
            "positions_known": int(placed.max()) if len(placed) else 0,
            "top3_ok": all((pos == k).sum() == 1 for k in (1, 2, 3)),
            "dup_positions": int(placed.duplicated().sum()),
            "overround": float(g["Market_Prob"].sum()) if "Market_Prob" in g else np.nan,
            "has_odds": bool(g["Odds"].notna().all()) if "Odds" in g else False,
            "has_horse": bool(g["Horse"].notna().all()) if "Horse" in g else False,
            "has_benter": bool(g["Benter_Score"].notna().any()) if "Benter_Score" in g else False,
            "attele": int(g["Discipline_Attele"].max()) if "Discipline_Attele" in g else -1,
        })
    t = pd.DataFrame(rows)
    t["_date"] = pd.to_datetime(t["Race_Date"], format="%d-%m-%Y", errors="coerce")
    return t.sort_values("_date").reset_index(drop=True)


def audit(df):
    L = []
    add = L.append
    real, legacy = split_real(df)
    rt = race_table(real) if len(real) else pd.DataFrame()

    add("DATA AUDIT - real_history_db.csv")
    add("=" * 60)
    add(f"Rows: {len(df)}   Columns: {df.shape[1]}")
    add(f"Real dated rows: {len(real)} in {real['Race_Date'].nunique() if len(real) else 0} races")
    add(f"Legacy rows (no date and/or Finish_Position < 0): {len(legacy)}  "
        f"-> {'EXCLUDED by backtest.py (good)' if len(legacy) else 'none'}")
    if len(legacy):
        add("  Legacy rows carry no date, odds or results; nothing should train on them.")

    if rt.empty:
        add("\nNo real races found. Stop here.")
        return L

    add("\n-- Coverage --")
    add(f"First race: {rt['_date'].min().date()}   Last race: {rt['_date'].max().date()}")
    span = (rt["_date"].max() - rt["_date"].min()).days + 1
    add(f"Calendar span: {span} days   Races: {len(rt)}   (about {len(rt) / span:.2f} per day)")
    gaps = rt["_date"].diff().dt.days.dropna()
    big = rt.loc[gaps[gaps > 3].index]
    add(f"Gaps longer than 3 days between consecutive races: {len(big)}")
    for _, r in big.head(8).iterrows():
        prev = rt.loc[r.name - 1, "_date"].date()
        add(f"   {prev} -> {r['_date'].date()}  ({int((r['_date'] - rt.loc[r.name - 1, '_date']).days)} days)")
    by_month = rt.groupby(rt["_date"].dt.to_period("M")).size()
    add("Races per month: " + ", ".join(f"{p}:{n}" for p, n in by_month.items()))
    years = rt["_date"].dt.year.nunique()
    add(f"Calendar years covered: {years}")
    if years < 3:
        add("  WARNING: under 3 years. Walk-forward testing across years is not possible yet, "
            "and seasonal effects cannot be separated from luck.")

    add("\n-- Result completeness --")
    add(f"Runners per race: min {rt['runners'].min()}, median {int(rt['runners'].median())}, max {rt['runners'].max()}")
    bad_top3 = rt[~rt["top3_ok"]]
    add(f"Races where positions 1, 2 and 3 are not each present exactly once: {len(bad_top3)}")
    for _, r in bad_top3.head(5).iterrows():
        add(f"   {r['Race_Date']}")
    dups = rt[rt["dup_positions"] > 0]
    add(f"Races with a repeated finishing position: {len(dups)}")
    vc = rt["positions_known"].value_counts().sort_index()
    add("Races by number of finishing positions known: " + ", ".join(f"{k} known:{v}" for k, v in vc.items()))
    add(f"  -> {int((rt['positions_known'] >= 4).sum())} races can test a Quarte, "
        f"{int((rt['positions_known'] >= 5).sum())} can test a 4+1/Quinte.")
    add(f"Runners finishing outside the known positions are stored as Finish_Position 0 "
        f"({int((real['Finish_Position'] == 0).sum())} rows). They are NOT necessarily 'last'.")

    add("\n-- Odds sanity --")
    ov = rt["overround"].dropna()
    add(f"Sum of market probabilities per race: mean {ov.mean():.3f}, min {ov.min():.3f}, max {ov.max():.3f}")
    add("  A real betting book sums to 1.00 or more (the 'overround'). The Journal's odds columns look like "
        "the newspapers' estimated morning prices (Paris Turf / Tierce Magazine), not live pool odds - worth "
        "confirming which column the parser stores. Races far from the typical value may be mis-parsed.")
    odd = ov[(ov < ov.mean() - 3 * ov.std()) | (ov > ov.mean() + 3 * ov.std())] if ov.std() > 0 else ov.iloc[0:0]
    add(f"Races whose overround is an outlier (> 3 std from the mean): {len(odd)}")
    mp = real["Market_Prob"].dropna()
    add(f"Market_Prob decimals: {int((mp.round(3) != mp).sum())} rows with finer than 3 decimals "
        f"(it is stored rounded; very short prices lose precision).")
    add(f"Races where every runner has stored raw Odds: {int(rt['has_odds'].sum())} of {len(rt)}")

    add("\n-- Identity and history (needed for past-performance features) --")
    for c in IDENTITY_COLS:
        if c in real.columns:
            n = int(real[c].notna().sum())
            add(f"{c:8} stored on {n:5} of {len(real)} real rows ({100 * n / len(real):.0f}%)")
    n_h = int(rt["has_horse"].sum())
    add(f"Races with horse names stored for every runner: {n_h} of {len(rt)}")
    if n_h < len(rt):
        add("  GAP: without horse names on older races, rolling form, days-since-last-run and "
            "disqualification history cannot be rebuilt for them. This is the main blocker for "
            "past-performance features and for a walk-forward test.")

    add("\n-- Placeholder check (features that barely vary) --")
    add(f"{'feature':16}{'distinct':>9}{'top value':>12}{'top share':>11}")
    for f in FEATURES:
        if f not in real.columns:
            continue
        s = real[f].dropna()
        if s.empty:
            add(f"{f:16}{'all blank':>9}")
            continue
        vc = s.round(4).value_counts(normalize=True)
        flag = "   <- mostly one value" if vc.iloc[0] > 0.5 else ""
        add(f"{f:16}{s.nunique():>9}{str(vc.index[0]):>12}{vc.iloc[0]:>10.0%}{flag}")
    add("A feature that is mostly a default (Driver_Rank 1.5, Weight_KG 0, Days_Rest from keywords) "
        "carries little real information, however good it looks in a table.")

    add("\n-- Kingsley-Benter factors --")
    if "Benter_Score" in real.columns:
        nb = int(rt["has_benter"].sum())
        add(f"Races with a stored Benter score: {nb} of {len(rt)}")
        for f in BENTER_FACTORS:
            if f in real.columns:
                add(f"   {f:18} stored on {int(real[f].notna().sum())} rows")
        if nb < len(rt):
            add("  GAP: the method cannot be judged until it is scored on the whole archive.")
    else:
        add("No Benter columns in the database.")

    add("\n-- Discipline --")
    if (rt["attele"] >= 0).any():
        vc = rt["attele"].map({1: "trot (attele)", 0: "gallop / other"}).value_counts()
        add(", ".join(f"{k}: {v} races" for k, v in vc.items()))

    add("\n-- Verdict --")
    n_races = len(rt)
    ok = []
    if n_races >= 300:
        ok.append(f"{n_races} real races is enough for a first honest backtest, but too few to detect a small edge "
                  f"(error bars are about +/-0.016 top-3 hits per race at 294 races).")
    else:
        ok.append(f"Only {n_races} races: error bars will swamp any small edge.")
    if years < 3:
        ok.append("Coverage is under 3 years: extend the archive backwards before trusting any strategy.")
    if n_h < len(rt):
        ok.append("Horse identity is missing on many races: store Horse/Perf/Odds/Driver/Trainer for every new race.")
    if len(legacy):
        ok.append("Legacy undated rows are inert; consider moving them to a separate file to avoid accidents.")
    for line in ok:
        add(" * " + line)
    return L


def main(path=DB_PATH):
    df = load(path)
    lines = audit(df)
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"\nSaved to {REPORT_PATH}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DB_PATH)
