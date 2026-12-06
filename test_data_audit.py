import numpy as np
import pandas as pd

import data_audit


def make_db():
    rows = []
    for d in ("01-10-2026", "02-10-2026"):
        for pos in (1, 2, 3, 4, 0, 0, 0, 0):
            rows.append({"Race_Date": d, "Finish_Position": pos, "Market_Prob": 0.12,
                         "Discipline_Attele": 1})
    rows.append({"Race_Date": np.nan, "Finish_Position": -1, "Market_Prob": 0.3, "Discipline_Attele": 1})
    return pd.DataFrame(rows)


def test_legacy_rows_are_split_off():
    real, legacy = data_audit.split_real(make_db())
    assert len(real) == 16 and len(legacy) == 1


def test_race_table_flags_complete_results():
    real, _ = data_audit.split_real(make_db())
    t = data_audit.race_table(real)
    assert len(t) == 2 and t["top3_ok"].all()
    assert (t["positions_known"] == 4).all()


def test_audit_runs_and_reports_gaps():
    text = "\n".join(data_audit.audit(make_db()))
    assert "Real dated rows: 16 in 2 races" in text
    assert "Legacy rows" in text and "under 3 years" in text
