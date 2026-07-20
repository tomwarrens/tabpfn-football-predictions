"""Tests for the submission gates: a clean file passes, every failure mode is caught."""
import numpy as np
import pandas as pd

from gates import clip_normalize, validate_submission, PCOLS


def good():
    return pd.DataFrame({
        "date": ["2026-06-27", "2026-06-27"],
        "home_team": ["Croatia", "Panama"],
        "away_team": ["Ghana", "England"],
        "predicted": ["home_win", "away_win"],
        "p_home_win": [0.63, 0.05],
        "p_draw": [0.24, 0.13],
        "p_away_win": [0.13, 0.82],
    })


def test_good_passes():
    assert validate_submission(good()) == []


def test_missing_column():
    assert any("missing columns" in m for m in validate_submission(good().drop(columns=["p_draw"])))


def test_rows_must_sum_to_one():
    df = good(); df.loc[0, "p_away_win"] = 0.50
    assert any("sum to 1" in m for m in validate_submission(df))


def test_strict_bounds_reject_zero_and_one():
    df = good(); df.loc[0, PCOLS] = [1.0, 0.0, 0.0]
    assert any("strictly inside" in m for m in validate_submission(df))


def test_duplicate_fixture():
    df = pd.concat([good(), good().iloc[[0]]], ignore_index=True)
    assert any("duplicate" in m for m in validate_submission(df))


def test_nan_detected():
    df = good(); df.loc[0, "p_draw"] = np.nan
    assert any("NaN" in m for m in validate_submission(df))


def test_coverage_missing_and_extra():
    fixtures = [{"date": "2026-06-27", "home_team": "Croatia", "away_team": "Ghana"},
                {"date": "2026-06-27", "home_team": "Jordan", "away_team": "Argentina"}]
    fails = validate_submission(good(), fixtures=fixtures)
    assert any("required fixtures" in m for m in fails)   # Jordan-Argentina absent
    assert any("unexpected" in m for m in fails)          # Panama-England extra


def test_clip_normalize_makes_valid():
    df = good(); df.loc[0, PCOLS] = [1.0, 0.0, 0.0]       # illegal 0/1
    out = clip_normalize(df)
    assert validate_submission(out) == []
    P = out[PCOLS].to_numpy()
    assert np.allclose(P.sum(1), 1.0) and (P > 0).all() and (P < 1).all()
