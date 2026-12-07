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
