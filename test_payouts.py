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


def test_roi_uses_each_races_own_ticket_price(tmp_path):
    p, st = str(tmp_path / "payouts.csv"), str(tmp_path / "stakes.csv")
    payouts.store(payouts.parse_journal_text(QUARTE + "\n" + FOUR_PLUS_ONE), p)
    # no price recorded yet -> refuse to guess
    with pytest.raises(KeyError):
        payouts.roi_for_ticket("QUARTE", "12-11-2026", True, path=p, stakes_path=st)
    pd.DataFrame([{"race_date": "12-11-2026", "bet": "QUARTE", "unit_stake_f": 500},
                  {"race_date": "13-11-2026", "bet": "4+1", "unit_stake_f": 250}]).to_csv(st, index=False)
    pay, roi = payouts.roi_for_ticket("QUARTE", "12-11-2026", True, "desordre", path=p, stakes_path=st)
    assert pay == 14000 and abs(roi - 27.0) < 1e-9
    pay2, roi2 = payouts.roi_for_ticket("4+1", "13-11-2026", True, "desordre", path=p, stakes_path=st)
    assert pay2 == 2500 and abs(roi2 - 9.0) < 1e-9          # different price on a different day
    assert payouts.roi_for_ticket("QUARTE", "12-11-2026", False, path=p, stakes_path=st) == (0.0, -1.0)
