import odds_snapshot as o

PROGRAMME = {"programme": {"reunions": [
    {"numOfficiel": 2, "courses": [{"numOrdre": 3, "heureDepart": 1000, "paris": [{"codePari": "TIERCE"}]}]},
    {"numOfficiel": 1, "courses": [{"numOrdre": 4, "heureDepart": 2000, "paris": [{"codePari": "QUINTE_PLUS"}, {"codePari": "TIERCE"}]}]}]}}


def test_quinte_plus_race_is_preferred():
    assert o.find_main_course(PROGRAMME) == (1, 4, "QUINTE_PLUS", 2000)


def test_no_main_course_returns_none():
    assert o.find_main_course({"programme": {"reunions": []}}) is None
    assert o.find_main_course(None) is None


def test_participants_are_flattened():
    data = {"participants": [{"numPmu": 8, "nom": "KISS ME DU LIVET", "statut": "PARTANT",
                              "dernierRapportDirect": {"rapport": 3.6}, "dernierRapportReference": {"rapport": 4.0}},
                             {"numPmu": 1, "nom": "X", "statut": "NON_PARTANT"}]}
    rows = o.parse_participants(data)
    assert rows[0]["odds_live"] == 3.6 and rows[0]["odds_ref"] == 4.0 and rows[1]["odds_live"] is None


PROG2 = {"programme": {"reunions": [{"numOfficiel": 1, "hippodrome": {"libelleCourt": "VINCENNES"}, "specialite": "ATTELE",
    "meteo": {"temperature": 7}, "courses": [{"numOrdre": 4, "discipline": "ATTELE", "distance": 2700,
    "libelle": "PRIX MELUSINA", "montantPrix": 56000, "penetrometre": {"intitule": "Bon"}}]}]}}


def test_course_info_track_and_conditions():
    c = o.parse_course_info(PROG2, 1, 4)
    assert c["hippodrome"] == "VINCENNES" and c["distance_m"] == 2700 and c["going"] == "Bon" and c["temperature"] == 7
    assert o.parse_course_info(PROG2, 9, 9) == {}


def test_participants_carry_horse_rider_and_equipment():
    r = o.parse_participants({"participants": [{"numPmu": 8, "nom": "KISS ME DU LIVET", "driver": "E. RAFFIN",
        "entraineur": "J.M. MAILLARD", "age": 6, "sexe": "FEMELLES", "musique": "1a2a4a", "placeCorde": 3,
        "deferre": "DEFERRE_4", "gainsParticipant": {"gainsCarriere": 148390}}]})[0]
    assert r["rider"] == "E. RAFFIN" and r["trainer"] == "J.M. MAILLARD" and r["draw"] == 3 and r["career_gains"] == 148390


def test_append_once_does_not_duplicate(tmp_path):
    import pandas as pd
    p = str(tmp_path / "x.csv"); df = pd.DataFrame([{"race_date": "d", "num": 1, "v": "a"}])
    o._append_once(p, df, ["race_date", "num"]); o._append_once(p, df, ["race_date", "num"])
    assert len(pd.read_csv(p)) == 1
