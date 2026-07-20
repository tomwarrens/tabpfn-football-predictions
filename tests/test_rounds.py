"""The round inference must reproduce the known World Cup brackets."""
from predict import load_data
from rounds import infer_rounds


def test_wc_round_counts():
    df = load_data()
    df["round"] = infer_rounds(df)
    for year in (2014, 2018):
        wc = df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == year)]
        counts = wc["round"].value_counts().to_dict()
        assert counts.get("group") == 48
        assert counts.get("R16") == 8
        assert counts.get("QF") == 4
        assert counts.get("SF") == 2
        assert counts.get("third_place") == 1
        assert counts.get("final") == 1


def test_2026_group_labeled():
    df = load_data()
    df["round"] = infer_rounds(df)
    wc26 = df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year == 2026)]
    assert (wc26["round"] == "group").sum() == 72
