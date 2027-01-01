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
