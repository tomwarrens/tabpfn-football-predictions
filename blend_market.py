"""Blend the raw TabPFN predictions toward the de-vigged betting market (an ensemble member;
TabPFN stays the base model, rules section 6).

Sharp vs retail. We pin two kinds of source:
  - sharp: Pinnacle and the Betfair Exchange, the prices professional money sets. Their
    de-vigged consensus is our estimate of the efficient, information-only probability.
  - retail: DraftKings, FanDuel, bet365, which shade toward public / patriotic money. Their
    consensus sits next to the sharp one so the gap (retail minus sharp) reads off how much of
    a favorite lean is crowd money rather than information (the "England tax").
The blend uses the SHARP consensus by default; retail is diagnostic. Books of one type are
de-vigged individually then averaged.

    submitted = w_model * TabPFN + (1 - w_model) * market, renormalized

Odds settle on the 90-minute match result. Update every book to the CLOSING line on match day
before the cutoff, then re-run. The model output does not change overnight (no match completes
between the QF and the SF), so only the odds refresh.

Runbook (match morning): fill the sharp decimal odds and refresh the retail odds below, bump
`retrieved`, run `python blend_market.py --report-only` to eyeball the sharp-vs-retail gap, then
`python blend_market.py` to write the submission.
"""
import argparse
import json

import numpy as np
import pandas as pd

from gates import clip_normalize, validate_submission, PCOLS, LABELS, provenance

W_MODEL = 1.0 / 3.0   # weight on TabPFN; the rest goes to the market

# format: "american" (US moneyline) or "decimal" (Pinnacle / Betfair). type: "sharp" or "retail".
# home/draw/away are None until filled; any book with a None field is skipped (not yet available).
MARKET = {
    ("France", "Spain"): {
        "note": "3-way match result (90-min regulation)",
        "retrieved": "PRELIMINARY - refresh to the 2026-07-14 closing line",
        "books": [
            {"name": "Pinnacle", "type": "sharp", "format": "decimal",
             "home": None, "draw": None, "away": None, "source": ""},
            {"name": "Betfair Exchange", "type": "sharp", "format": "decimal",
             "home": None, "draw": None, "away": None, "source": ""},
            {"name": "DraftKings", "type": "retail", "format": "american",
             "home": 135, "draw": 220, "away": 220,
             "source": "https://news.bet365.com/en-gb/article/france-v-spain-world-cup-betting-odds/2026071021300384511"},
            {"name": "FanDuel", "type": "retail", "format": "american",
             "home": 130, "draw": 220, "away": 220,
             "source": "https://www.si.com/betting/france-vs-spain-opening-odds-for-world-cup-semifinals-01kx6wsngfdv"},
        ],
    },
    ("England", "Argentina"): {
        "note": "3-way match result (90-min regulation)",
        "retrieved": "PRELIMINARY - refresh to the 2026-07-15 closing line",
        "books": [
            {"name": "Pinnacle", "type": "sharp", "format": "decimal",
             "home": None, "draw": None, "away": None, "source": ""},
            {"name": "Betfair Exchange", "type": "sharp", "format": "decimal",
             "home": None, "draw": None, "away": None, "source": ""},
            {"name": "DraftKings", "type": "retail", "format": "american",
             "home": 155, "draw": 200, "away": 205,
             "source": "https://dknetwork.draftkings.com/2026/07/12/world-cup-2026-argentina-vs-england-opening-odds-2/"},
            {"name": "FanDuel", "type": "retail", "format": "american",
             "home": 160, "draw": 190, "away": 210,
             "source": "https://www.sportsbettingdime.com/news/soccer/england-vs-argentina-odds-opening-lines-world-cup-semifinal/"},
        ],
    },
}

PREFER_DEFAULT = ["sharp", "retail", "all"]


def american_to_prob(a):
    """Implied (with-vig) probability from American moneyline odds."""
    return 100.0 / (a + 100.0) if a > 0 else (-a) / (-a + 100.0)


def decimal_to_prob(d):
    """Implied (with-vig) probability from decimal odds."""
    return 1.0 / d


def _has_odds(book):
    return all(book.get(k) is not None for k in ("home", "draw", "away"))


def book_devig(book):
    """One book's [home, draw, away] odds -> de-vigged probabilities summing to 1."""
    conv = american_to_prob if book["format"] == "american" else decimal_to_prob
    raw = np.array([conv(book["home"]), conv(book["draw"]), conv(book["away"])], float)
    return raw / raw.sum()


def consensus(entry, book_type=None):
    """Average de-vigged probabilities across the game's books of `book_type` (all if None).
    Returns None when no such book has its odds filled in yet."""
    ps = [book_devig(b) for b in entry["books"]
          if _has_odds(b) and (book_type is None or b["type"] == book_type)]
    if not ps:
        return None
    m = np.mean(ps, axis=0)
    return m / m.sum()


def market_for_blend(entry, prefer):
    """First available consensus in preference order; returns (probs, source_label)."""
    for t in prefer:
        c = consensus(entry, None if t == "all" else t)
        if c is not None:
            return c, t
    return None, None


def _fmt(p):
    return "n/a" if p is None else "  ".join(f"{x:.4f}" for x in p)


def report(market):
    """Print sharp vs retail vs gap per fixture; needs no model file."""
    print("de-vigged 90-min probabilities  [home / draw / away]\n")
    for (h, a), entry in market.items():
        s = consensus(entry, "sharp")
        r = consensus(entry, "retail")
        print(f"{h} vs {a}")
        print(f"  sharp   {_fmt(s)}")
        print(f"  retail  {_fmt(r)}")
        if s is not None and r is not None:
            gap = r - s
            gapstr = "  ".join(f"{x:+.4f}" for x in gap)
            print(f"  gap r-s {gapstr}    retail lean on {h}: {gap[0]:+.1%}  (>0 = crowd over-backs {h})")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="predictions_20260713.model.csv")
    ap.add_argument("--out", default="predictions_20260713.csv")
    ap.add_argument("--data", default="results.csv")
    ap.add_argument("--source-url",
                    default="https://raw.githubusercontent.com/martj42/international_results/master/results.csv")
    ap.add_argument("--w-model", type=float, default=W_MODEL)
    ap.add_argument("--market-type", default="sharp", choices=["sharp", "retail", "all"],
                    help="which book consensus feeds the blend (falls back if that type is empty)")
    ap.add_argument("--report-only", action="store_true",
                    help="print sharp vs retail vs gap and exit (no blend, no write)")
    args = ap.parse_args()

    if args.report_only:
        report(MARKET)
        return

    prefer = [args.market_type] + [t for t in PREFER_DEFAULT if t != args.market_type]

    df = pd.read_csv(args.model)
    market_used, blended_rows = {}, []
    for _, r in df.iterrows():
        key = (r["home_team"], r["away_team"])
        if key not in MARKET:
            raise SystemExit(f"no pinned market odds for fixture {key}")
        entry = MARKET[key]
        model_p = np.array([r["p_home_win"], r["p_draw"], r["p_away_win"]], float)
        mkt, used = market_for_blend(entry, prefer)
        if mkt is None:
            raise SystemExit(f"no usable odds filled in for fixture {key}")
        blend = args.w_model * model_p + (1 - args.w_model) * mkt
        blend = blend / blend.sum()
        blended_rows.append(blend)
        s, rt = consensus(entry, "sharp"), consensus(entry, "retail")
        market_used[f"{key[0]} vs {key[1]}"] = {
            "model": [round(float(x), 4) for x in model_p],
            "sharp": None if s is None else [round(float(x), 4) for x in s],
            "retail": None if rt is None else [round(float(x), 4) for x in rt],
            "market_used": used,
            "market_used_prob": [round(float(x), 4) for x in mkt],
            "blended": [round(float(x), 4) for x in blend],
        }

    out = df[["date", "home_team", "away_team"]].copy()
    B = np.vstack(blended_rows)
    out["predicted"] = np.array(LABELS)[B.argmax(1)]
    for j, c in enumerate(PCOLS):
        out[c] = B[:, j]

    out = clip_normalize(out)
    problems = validate_submission(out)
    if problems:
        raise SystemExit("blended submission failed validation: " + "; ".join(problems))
    out.to_csv(args.out, index=False)

    rec = provenance(args.data, args.source_url)
    rec["blend"] = {
        "method": "submitted = w_model * TabPFN + (1 - w_model) * market, renormalized",
        "w_model": args.w_model,
        "market_type": args.market_type,
        "model_file": args.model,
        "rationale": "defend thin lead; sharp de-vigged market is the efficient single-game "
                     "estimate, TabPFN stays the base model (rules section 6)",
        "market_books": {f"{h} vs {a}": v["books"] for (h, a), v in MARKET.items()},
        "per_fixture": market_used,
    }
    with open(args.out.replace(".csv", ".provenance.json"), "w") as fh:
        json.dump(rec, fh, indent=2)

    print(f"blended {len(out)} fixtures (w_model={args.w_model:.3f}, market={args.market_type}) -> {args.out}\n")
    for r in out.itertuples():
        print(f"  {r.date}  {r.home_team:>10} vs {r.away_team:<10}  -> {r.predicted:<9}  "
              f"H {r.p_home_win:5.1%} | D {r.p_draw:5.1%} | A {r.p_away_win:5.1%}")
    print("\nper-fixture  model / sharp / retail / blend  (market used in parens):")
    for k, v in market_used.items():
        print(f"  {k}  (used: {v['market_used']})")
        print(f"    model  {v['model']}")
        print(f"    sharp  {v['sharp']}")
        print(f"    retail {v['retail']}")
        print(f"    blend  {v['blended']}")


if __name__ == "__main__":
    main()
