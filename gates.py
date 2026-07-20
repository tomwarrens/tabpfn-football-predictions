"""Submission gates (part D): hard pass/fail checks on a predictions CSV before upload,
probability clipping, and a reproducibility provenance record.

The platform validator requires valid team codes, no missing fields, every outcome
probability strictly in (0,1), and the three summing to 1; a missing match is scored as
uniform 0.33. These checks mirror that and fail closed, so a bad file never gets sent.
"""
import hashlib
import json
import os
import subprocess

import numpy as np
import pandas as pd

REQUIRED_COLS = ["date", "home_team", "away_team", "predicted",
                 "p_home_win", "p_draw", "p_away_win"]
PCOLS = ["p_home_win", "p_draw", "p_away_win"]
LABELS = ["home_win", "draw", "away_win"]


def clip_normalize(df, eps=1e-4):
    """Clip probabilities to [eps, 1-eps], renormalize each row to 1, refresh `predicted`."""
    df = df.copy()
    P = np.clip(df[PCOLS].to_numpy(float), eps, 1 - eps)
    P = P / P.sum(1, keepdims=True)
    df[PCOLS] = P
    df["predicted"] = np.array(LABELS)[P.argmax(1)]
    return df


def validate_submission(df, fixtures=None, tol=1e-6):
    """Return a list of failure messages; an empty list means every gate passed."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]
    fail = []
    P = df[PCOLS].to_numpy(float)
    finite = np.isfinite(P).all()
    if not finite:
        fail.append("NaN/inf in probabilities")
    elif (P <= 0).any() or (P >= 1).any():
        fail.append("probabilities not strictly inside (0,1)")
    if finite and (np.abs(P.sum(1) - 1) > tol).any():
        fail.append("rows do not sum to 1")
    if df[["home_team", "away_team"]].isna().any().any():
        fail.append("missing team names")
    dup = int(df.duplicated(["date", "home_team", "away_team"]).sum())
    if dup:
        fail.append(f"{dup} duplicate fixtures")
    if fixtures is not None:
        key = ["date", "home_team", "away_team"]
        have = set(map(tuple, df[key].astype(str).itertuples(index=False)))
        want = set(map(tuple, pd.DataFrame(fixtures)[key].astype(str).itertuples(index=False)))
        if want - have:
            fail.append(f"missing {len(want - have)} required fixtures")
        if have - want:
            fail.append(f"{len(have - want)} unexpected fixtures")
    return fail


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def provenance(data_path, source_url):
    """Capture what is needed to reproduce a submission from frozen inputs (rules section 6)."""
    df = pd.read_csv(data_path)
    return {
        "source_url": source_url,
        "retrieved_at": pd.Timestamp(os.path.getmtime(data_path), unit="s").isoformat(),
        "data_sha256": _sha256(data_path),
        "rows": int(len(df)),
        "latest_date": str(pd.to_datetime(df["date"]).max().date()),
        "git_commit": _git_commit(),
    }


def write_provenance(data_path, source_url, out_path):
    rec = provenance(data_path, source_url)
    with open(out_path, "w") as fh:
        json.dump(rec, fh, indent=2)
    return rec
