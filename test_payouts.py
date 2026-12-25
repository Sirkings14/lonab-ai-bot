import pandas as pd
import pytest

import payouts

# Text copied from real Journal result blocks (13/11, 12/11, 21/11, 22/11, 23/11 2026).
QUARTE = '''RESULTATS DES COURSES GAINS EN F CFA
"QUARTE" DU JEUDI 12/11/2026
 - Arrivée : 2 – 1 – 13 – 6
 - NPO : 17 NP : 0
 - Tombé : 0
 - Disqualifiés : 5 – 10
Ordre : 210 500 F (245 G)
Désordre : 14 000 F (5 374 G)
Couplé Gagnant : 7 500 F (1 726 G)
Couplé Placé A : 2 500 F (2 399 G)
Couplé Placé B : 2 500 F (2 340 G)
Couplé Placé C : 16 000 F (421 G)
Masse à partager : 126 808 500 F
Masse à partager : 31 528 500 F
JOURNAL HIPPIQUE
Fondé le 18 Juillet 1995'''

FOUR_PLUS_ONE = '''"4+1" DU VENDREDI 13/11/2026
 - Arrivée : 8 – 13 – 2 – 6 – 5
 - NPO : 0 NP : 0
Ordre : 557 500 F (157 G)
Désordre : 2 500 F (45 809 G)
Bonus : 500 F (29 332 G)
Couplé Gagnant : 16 000 F (1 215 G)
Couplé Placé A : 4 000 F (2 468 G)
Couplé Placé B : 4 000 F (2 355 G)
Couplé Placé C : 4 500 F (2 142 G)
Masse à partager : 216 716 000 F
Masse à partager : 48 371 000 F'''

TIERCE = '''""TIERCE " DU SAMEDI 21/11/2026
 - Arrivée : 12 - 8 - 1
 - NPO : 14 NP : 10
Ordre : 24 500 F (2 115 G)
Désordre : 2 500 F (18 436 G)
Couplé venant : 1 000 F (12 118 G)
Couplé Gagnant : 9 000 F (1 038 G)
Couplé Placé A : 2 000 F (1 967 G)
Couplé Placé B : 3 500 F (1 334 G)
Couplé Placé C : 1 000 F (3 955 G)
Masse à partager : 110 025 500 F
Masse à partager : 21 900 000 F'''


def one(text):
    recs = payouts.parse_journal_text(text)
    assert len(recs) == 1
    return recs[0]


def test_quarte_parsed_and_checksums():
    r = one(QUARTE)
    assert (r["bet"], r["race_date"], r["arrival"], r["positions"]) == ("QUARTE", "12-11-2026", "02-01-13-06", 4)
    assert (r["ordre_f"], r["ordre_winners"]) == (210500, 245)
    assert (r["desordre_f"], r["desordre_winners"]) == (14000, 5374)
    assert r["pool_main_f"] == 126808500 and r["pool_couple_f"] == 31528500
    assert r["paid_main_f"] == 126808500 and r["checksum_ok"]


def test_four_plus_one_includes_bonus_in_checksum():
    r = one(FOUR_PLUS_ONE)
    assert r["bet"] == "4+1" and r["positions"] == 5
    assert r["bonus_f"] == 500 and r["bonus_winners"] == 29332
    assert r["checksum_ok"]


def test_tierce_with_couple_venant():
    r = one(TIERCE)
    assert r["bet"] == "TIERCE" and r["positions"] == 3
    assert r["couple_venant_f"] == 1000 and r["checksum_ok"]


def test_wrong_number_fails_checksum():
    r = one(QUARTE.replace("14 000 F (5 374 G)", "14 000 F (5 375 G)"))
    assert not r["checksum_ok"]


def test_two_blocks_in_one_page():
    recs = payouts.parse_journal_text(QUARTE + "\n" + FOUR_PLUS_ONE)
    assert [r["bet"] for r in recs] == ["QUARTE", "4+1"]
    assert all(r["checksum_ok"] for r in recs)


def test_store_is_idempotent(tmp_path):
    p = str(tmp_path / "payouts.csv")
    recs = payouts.parse_journal_text(QUARTE + "\n" + TIERCE)
    assert payouts.store(recs, p) == 2
    assert payouts.store(recs, p) == 0
    df = payouts.load_store(p)
    assert len(df) == 2 and df["checksum_ok"].all()


def test_ticket_price_comes_from_the_bet_type(tmp_path):
    p, st = str(tmp_path / "payouts.csv"), str(tmp_path / "stakes.csv")     # stakes.csv absent: table is used
    payouts.store(payouts.parse_journal_text(QUARTE + "\n" + FOUR_PLUS_ONE + "\n" + TIERCE), p)
    assert payouts.stake_for("12-11-2026", "QUARTE", st) == 200
    assert payouts.stake_for("21-11-2026", "TIERCE", st) == 200
    assert payouts.stake_for("13-11-2026", "4+1", st) == 300
    pay, roi = payouts.roi_for_ticket("QUARTE", "12-11-2026", True, "desordre", path=p, stakes_path=st)
    assert pay == 14000 and abs(roi - 69.0) < 1e-9                           # 14 000 / 200 - 1
    pay, roi = payouts.roi_for_ticket("4+1", "13-11-2026", True, "desordre", path=p, stakes_path=st)
    assert pay == 2500 and abs(roi - (2500 / 300 - 1)) < 1e-9
    assert payouts.roi_for_ticket("QUARTE", "12-11-2026", False, path=p, stakes_path=st) == (0.0, -1.0)


def test_stakes_csv_overrides_one_race_only(tmp_path):
    st = str(tmp_path / "stakes.csv")
    pd.DataFrame([{"race_date": "12-11-2026", "bet": "QUARTE", "unit_stake_f": 500}]).to_csv(st, index=False)
    assert payouts.stake_for("12-11-2026", "QUARTE", st) == 500
    assert payouts.stake_for("13-11-2026", "QUARTE", st) == 200


def test_unknown_bet_has_no_price(tmp_path):
    with pytest.raises(KeyError):
        payouts.stake_for("12-11-2026", "SUPER5", str(tmp_path / "stakes.csv"))


def test_desordre_line_is_not_read_as_ordre():
    r = one(QUARTE.replace("Ordre : 210 500 F (245 G)\n", ""))
    assert r["ordre_f"] is None and r["desordre_f"] == 14000


def test_arrival_survives_text_from_the_next_column_on_the_same_line():
    r = one(QUARTE.replace(" - Arrivée : 2 – 1 – 13 – 6", " - Arrivée : 2 – 1 – 13 – 6 Désordre : 14 000 F"))
    assert r["arrival"] == "02-01-13-06" and r["positions"] == 4


def test_pool_may_exceed_payouts_by_rounding_but_not_by_much():
    assert one(QUARTE.replace("126 808 500 F", "126 873 500 F"))["checksum_ok"]            # +65 000 F: rounding
    assert not one(QUARTE.replace("126 808 500 F", "136 808 500 F"))["checksum_ok"]        # +10 000 000 F: no
    assert not one(QUARTE.replace("126 808 500 F", "126 700 000 F"))["checksum_ok"]        # paid more than pool


def test_same_block_twice_is_stored_once(tmp_path):
    p = str(tmp_path / "payouts.csv")
    broken_copy = QUARTE.replace("Masse à partager : 31 528 500 F", "")                    # second copy parses worse
    assert payouts.store(payouts.parse_journal_text(broken_copy + "\n" + QUARTE), p) == 1
    df = payouts.load_store(p)
    assert len(df) == 1 and df.iloc[0]["pool_couple_f"] == 31528500


OFFICIAL_4P1 = """''4+1'' DU MERCREDI 25/11/2026
ARR : 8 - 7 - 1 - 10 - 5 NPO : 00 NP:00
GAINS NOMBRE GAGNANTS
ORDRE : 21 615 000 3
DESORDRE : 92 500 571
BONUS : 4 500 9 583
MAP "4+1" : 160 786 000
GAINS NOMBRE GAGNANTS
GAGNANT : 25 500 712
PLACE A : 5 500 1 640
PLACE B : 7 500 1 199
PLACE C : 9 000 986
MAP COUPLES : 45 042 500
MAP GENERALE : 205 828 500
25/11/2026"""

# Same numbers as the Journal's 12 Nov Quarte block, laid out like an official sheet.
OFFICIAL_QUARTE = """''QUARTE'' DU JEUDI 12/11/2026
ARR : 2 - 1 - 13 - 6 NPO : 17 NP:00
GAINS NOMBRE GAGNANTS
ORDRE : 210 500 245
DESORDRE : 14 000 5 374
MAP QUARTE : 126 808 500
GAGNANT : 7 500 1 726
PLACE A : 2 500 2 399
PLACE B : 2 500 2 340
PLACE C : 16 000 421
MAP COUPLES : 31 528 500
MAP GENERALE : 158 337 000"""


def test_official_sheet_real_4plus1_parses_exactly():
    r = payouts.parse_official_text(OFFICIAL_4P1)[0]
    assert (r["bet"], r["race_date"], r["arrival"], r["positions"]) == ("4+1", "25-11-2026", "08-07-01-10-05", 5)
    assert (r["ordre_f"], r["ordre_winners"]) == (21615000, 3)
    assert (r["desordre_f"], r["desordre_winners"]) == (92500, 571)      # "92 500 571" is not 92 500 571 F
    assert (r["bonus_f"], r["bonus_winners"]) == (4500, 9583)
    assert (r["couple_gagnant_f"], r["couple_gagnant_winners"]) == (25500, 712)
    assert (r["couple_place_c_f"], r["couple_place_c_winners"]) == (9000, 986)
    assert r["pool_main_f"] == 160786000 and r["pool_couple_f"] == 45042500 and r["map_general_f"] == 205828500
    assert r["checksum_ok"] and r["gap_main_f"] == 0 and r["source"] == "official"


def test_official_quarte_layout():
    r = payouts.parse_official_text(OFFICIAL_QUARTE)[0]
    assert r["bet"] == "QUARTE" and r["positions"] == 4 and r["checksum_ok"]
    assert (r["desordre_f"], r["desordre_winners"]) == (14000, 5374)
    assert (r["couple_place_c_f"], r["couple_place_c_winners"]) == (16000, 421)


def test_number_split_ambiguity():
    assert (92500, 571) in payouts.number_splits("92 500 571")[1]
    assert (92, 500571) in payouts.number_splits("92 500 571")[1]          # rejected later: not a multiple of 500


def test_parse_any_text_picks_the_right_parser():
    assert payouts.parse_any_text(OFFICIAL_4P1)[0]["source"] == "official"
    assert payouts.parse_any_text(QUARTE)[0]["source"] == "journal"


def test_official_replaces_journal_and_reports_disagreements(tmp_path):
    p = str(tmp_path / "payouts.csv")
    payouts.store(payouts.parse_journal_text(QUARTE.replace("14 000 F (5 374 G)", "14 500 F (5 374 G)")), p)
    payouts.DISAGREEMENTS.clear()
    off = payouts.parse_official_text(OFFICIAL_QUARTE)
    assert payouts.store(off, p) == 1
    df = payouts.load_store(p)
    assert len(df) == 1 and df.iloc[0]["source"] == "official" and df.iloc[0]["desordre_f"] == 14000
    assert any(d[2] == "desordre_f" for d in payouts.DISAGREEMENTS)
    assert payouts.store(off, p) == 0                                        # idempotent


def test_failed_blocks_keep_their_raw_text():
    payouts.FAILED_BLOCKS.clear()
    payouts.parse_journal_text(QUARTE.replace("14 000 F (5 374 G)", "14 000 F (5 999 G)"))
    assert payouts.FAILED_BLOCKS and "5 999" in payouts.FAILED_BLOCKS[0][3]


# Raw text copied from real official sheets whose PDF text has stray spaces inside numbers.
RAW_11_09 = """''4+1'' DU VENDREDI 11/09/2026
ARR : 5 - 8 - 14 - 7 - 11 NPO : 00 NP:00
GAINS NOMBRE GAGNANTS
ORDRE : 1 119 500 78
DESORDRE : 1 4 500 7 145
BONUS : 5 00 32 782
MAP "4+1" : 207 314 500
GAINS NOMBRE GAGNANTS
GAGNANT : 9 500 2 025
PLACE A : 2 500 3 361
PLACE B : 1 000 9 425
PLACE C : 2 000 4 018
MAP COUPLES : 45 101 000
MAP GENERALE : 252 415 500
11/09/2026"""

# Ordre unclaimed ("- 0", REPORT ORD.) and a carry-over line that looks like a header.
RAW_06_09 = """''4+1'' DU DIMANCHE 06/09/2026
ARR : 9 - 2 - 16 - 12 - 1 NPO : 00 NP:00
GAINS NOMBRE GAGNANTS
ORDRE : - 0
DESORDRE : 1 341 500 48
BONUS : 5 3 000 925
REPORT ORD.
''4+1'' DU MERCREDI 09/09/2026: 53 448 264
MAP "4+1" : 166 865 264
GAINS NOMBRE GAGNANTS
GAGNANT : 86 500 237
PLACE A : 20 500 495
PLACE B : 32 500 315
PLACE C : 20 500 491
MAP COUPLES : 50 951 000
MAP GENERALE : 217 816 264
06/09/2026"""


def test_stray_spaces_inside_numbers_are_repaired():
    r = payouts.parse_official_text(RAW_11_09)[0]
    assert (r["ordre_f"], r["ordre_winners"]) == (1119500, 78)
    assert (r["desordre_f"], r["desordre_winners"]) == (14500, 7145)
    assert (r["bonus_f"], r["bonus_winners"]) == (500, 32782)
    assert r["checksum_ok"] and r["gap_main_f"] == 0


def test_unclaimed_ordre_and_carryover_line():
    recs = payouts.parse_official_text(RAW_06_09)
    assert len(recs) == 1                                   # the 09/09 carry-over line is not a new sheet
    r = recs[0]
    assert r["race_date"] == "06-09-2026" and r["ordre_unclaimed"]
    assert r["ordre_f"] is None and r["ordre_winners"] == 0
    assert (r["bonus_f"], r["bonus_winners"]) == (53000, 925)
    assert r["pool_main_f"] == 166865264 and r["checksum_ok"]


def test_a_worse_record_never_replaces_a_better_one(tmp_path):
    p = str(tmp_path / "payouts.csv")
    good = payouts.parse_journal_text(QUARTE)
    payouts.store(good, p)
    bad_official = payouts.parse_official_text(OFFICIAL_QUARTE.replace("14 000 5 374", "14 000 5 999"))
    assert not bad_official[0]["checksum_ok"]
    assert payouts.store(bad_official, p) == 0
    assert payouts.load_store(p).iloc[0]["source"] == "journal"
    better = payouts.parse_official_text(OFFICIAL_QUARTE)
    assert payouts.store(better, p) == 1 and payouts.load_store(p).iloc[0]["source"] == "official"


# Journal blocks copied from real failed runs (article text between the lines removed).
J_BONUS_DOT = """"4+1" DU MARDI 25/08/2026 Ordre : 13 228 500 F (5 G)
- Arrivée : 14 - 9 - 11 - 6 - 3
Désordre : 161 500 F (400 G)
Bonus. : 8 000 F (4 258 G)
Masse à partager : 164 806 500 F"""

J_TIERCE_VENANT = """"QUARTE" DU JEUDI 20/08/2026 Ordre : 4 609 500 F (10 G)
- Arrivée : 11 – 15 – 6 – 9 Désordre : 99 000 F (695 G)
Tiercé Venant : 49 500 F (477 G)
Masse à partager : 138 511 500 F"""

J_SPACED_COUPLE = """"4+1" DU VENDREDI 18/09/2026 Ordre : 28 114 000 F (3 G)
- Arrivée : 6 - 1 - 5 - 4 - 14
Désordre : 207 000 F (305 G)
Bonus : 4 500 F (13 538 G)
Masse à partager : 208 398 000 F
Couplé Gagnant : 29 000 F (667 G)
- 6è : 9 MANDARINA DE LOU C o uplé Placé A : 7 500 F (1 264 G)
C o uplé Placé B : 9 000 F (1 044 G)
Couplé Placé C : 1 500 F (5 500 G)
Masse à partager : 46 469 000 F"""


def test_bonus_with_a_dot():
    r = one(J_BONUS_DOT)
    assert (r["bonus_f"], r["bonus_winners"]) == (8000, 4258) and r["checksum_ok"]


def test_quarte_tierce_venant_line():
    r = one(J_TIERCE_VENANT)
    assert (r["tierce_venant_f"], r["tierce_venant_winners"]) == (49500, 477) and r["checksum_ok"]


def test_letter_spaced_couple_lines():
    r = one(J_SPACED_COUPLE)
    assert (r["couple_place_a_f"], r["couple_place_a_winners"]) == (7500, 1264)
    assert (r["couple_place_b_f"], r["couple_place_b_winners"]) == (9000, 1044)
    assert r["pool_couple_f"] == 46469000 and r["checksum_ok"]


OFF_28_01 = """''4+1'' DU MERCREDI 28/01/2026
ARR : 2-5-3-6-16 NPO : 1 NP: 4
GAINS NOMBRE GAGNANTS
ORDRE : 1 2 492 000 4
DESORDRE : 3 4 000 1 968
QUARTE V. : 6 500 5 401
BONUS : 1 500 4 265
MAP "4+1" : 158 384 000
GAINS NOMBRE GAGNANTS
GAGNANT : 4 8 500 404
PLACE A : 1 2 500 775
PLACE B : 2 500 3 767
PLACE C : 1 0 000 972
MAP COUPLES : 48 419 000
MAP GENERALE : 206 803 000
28/01/2026"""

J_PLACE_AB = """"4+1" DU DIMANCHE 29/03/2026 Ordre : 4 519 000 F (10 G)
- Arrivée : 2-5-9-3-14 ou 2-9-5-3-14
Désordre : 90 000 F (163 G)
Bonus : 4 500 F (21 804 G)
Masse à partager : 157 978 000 F
Couplé Gagnant : 5 000 F (3 482 G)
Couplé Placé A=Placé B : 2 500 F (7 249 G)
Couplé Placé C : 5 000 F (1 736 G)
Masse à partager : 44 212 500 F"""


def test_official_quarte_venant_and_stray_spaces():
    r = payouts.parse_official_text(OFF_28_01)[0]
    assert (r["quarte_venant_f"], r["quarte_venant_winners"]) == (6500, 5401)
    assert (r["ordre_f"], r["ordre_winners"]) == (12492000, 4)
    assert (r["couple_place_c_f"], r["couple_place_c_winners"]) == (10000, 972)
    assert r["checksum_ok"] and r["gap_main_f"] == 0


def test_journal_place_a_equals_place_b_line():
    r = one(J_PLACE_AB)
    assert (r["couple_place_ab_f"], r["couple_place_ab_winners"]) == (2500, 7249)
    assert r["arrival"] == "02-05-09-03-14" and r["checksum_ok"]


def test_letter_spaced_ordre_and_accented_venant():
    r = one('"4+1" DU VENDREDI 30/01/2026 O r d r e : 1 704 000 F (53 G)\nDésordre : 10 000 F (12 241 G)')
    assert (r["ordre_f"], r["ordre_winners"]) == (1704000, 53)
    q = one('""QUARTE" DU JEUDI 12/02/2026 Ordre : 253 500 F (183 G)\nTierce vénant : 2 000 F (4 309 G)')
    assert (q["tierce_venant_f"], q["tierce_venant_winners"]) == (2000, 4309)


def test_desordre_not_taken_for_a_letter_spaced_ordre():
    r = one('"4+1" DU VENDREDI 30/01/2026 Ordre : - 0\nD é s o r d r e : 10 000 F (12 241 G)')
    assert r["ordre_f"] is None and r["desordre_f"] == 10000


def test_official_place_a_equals_place_b_without_colon():
    txt = """''4+1'' DU DIMANCHE 29/03/2026
ARR : 2-5-9-3-14 ou 2-9-5-3-14 NPO : 00 NP:00
ORDRE : 4 519 000 10
DESORDRE : 9 0 000 163
BONUS : 4 500 21 804
MAP "4+1" : 157 978 000
GAGNANT : 5 000 3 482
PLACE A =PLACE B 2 500 7 249
PLACE C : 5 000 1 736
MAP COUPLES : 44 212 500
MAP GENERALE : 202 190 500"""
    r = payouts.parse_official_text(txt)[0]
    assert (r["couple_place_ab_f"], r["couple_place_ab_winners"]) == (2500, 7249)
    assert r["arrival"] == "02-05-09-03-14" and r["checksum_ok"]


def test_communautaire_pool_is_flagged_not_silently_trusted():
    r = one(J_BONUS_DOT.replace("Masse à partager : 164 806 500 F", "Masse à partager Communautaire : 492 342 500 F"))
    assert r["pool_communautaire"] and r["pool_main_f"] is None and not r["checksum_ok"]
