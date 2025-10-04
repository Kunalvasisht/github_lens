# analyze_rule_scores.py
import os
import json
import math
import statistics
import csv
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

load_dotenv()

# Base directory for all data (set by orchestrator via BASE_DATA_DIR env var, default "data")
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "data")

SIGNALS_DIR = Path(BASE_DATA_DIR) / "signals"
OUT = Path(BASE_DATA_DIR) / "report"
OUT.mkdir(parents=True, exist_ok=True)

def gather_rule_scores():
    files = sorted(SIGNALS_DIR.glob("*.signals.json"))
    scores = []
    recs = []
    for f in files:
        j = json.load(open(f, "r", encoding="utf-8"))
        rs = float(j.get("rule_score") or 0.0)
        scores.append(rs)
        recs.append({"sha": j.get("sha"), "author": j.get("author"), "rule_score": rs})
    return scores, recs

def percentile(data, p):
    if not data:
        return None
    s = sorted(data)
    k = (len(s)-1) * (p/100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    d0 = s[f] * (c - k)
    d1 = s[c] * (k - f)
    return d0 + d1

def text_histogram(data, bins=10, width=40):
    if not data:
        return ""
    mi, ma = min(data), max(data)
    if mi == ma:
        return f"All values equal: {mi:.3f}"
    counts = [0]*bins
    for v in data:
        # ensure index within range
        idx = int((v - mi) / (ma - mi) * (bins-1))
        idx = max(0, min(bins-1, idx))
        counts[idx] += 1
    maxc = max(counts)
    lines = []
    for i, c in enumerate(counts):
        lo = mi + (ma-mi)*i/bins
        hi = mi + (ma-mi)*(i+1)/bins
        bar = "#" * int((c / maxc) * width) if maxc > 0 else ""
        lines.append(f"{lo:7.3f} - {hi:7.3f} | {c:5d} {bar}")
    return "\n".join(lines)

def suggest_fixed_max(data):
    if not data:
        return None
    p95 = percentile(data, 95)
    p99 = percentile(data, 99)
    mx = max(data)
    mean = statistics.mean(data) if data else 0.0
    sd = statistics.pstdev(data) if data else 0.0
    # choose candidate as slightly above p95 (10% overhead)
    cand = math.ceil((p95 or mx) * 1.10)
    # ensure candidate >= max observed (safer to not pick below max)
    cand = max(cand, math.ceil(mx))
    # round to human-friendly bucket
    if cand <= 10:
        cand_round = cand
    elif cand <= 50:
        cand_round = math.ceil(cand/5)*5
    elif cand <= 200:
        cand_round = math.ceil(cand/10)*10
    else:
        cand_round = math.ceil(cand/50)*50
    return {"p95": p95, "p99": p99, "max": mx, "mean": mean, "std": sd, "candidate": cand_round}

def main():
    data, recs = gather_rule_scores()
    n = len(data)
    print("Found", n, "signal files with rule_score.")
    if n == 0:
        return
    mn, mx = min(data), max(data)
    print(f"min={mn:.3f}, max={mx:.3f}, mean={statistics.mean(data):.3f}, median={statistics.median(data):.3f}, stdev={statistics.pstdev(data):.3f}")
    for p in (0,1,5,10,25,50,75,90,95,99,100):
        val = percentile(data, p)
        print(f"P{p:02d}: {val:.4f}")
    print("\nHistogram (approx):")
    print(text_histogram(data, bins=12, width=40))
    sug = suggest_fixed_max(data)
    print("\nSuggested fixed MAX_RULE_SCORE (percentile based):")
    print(json.dumps(sug, indent=2))

    # write CSV of raw rule scores for manual inspection
    csvp = OUT / "rule_scores.csv"
    with open(csvp, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["sha","author","rule_score"])
        for r in recs:
            w.writerow([r["sha"], r["author"], r["rule_score"]])
    print("Wrote raw rule_scores CSV to", csvp)

    # write analysis summary JSON for downstream use
    summary = {
        "n_commits": n,
        "min": mn,
        "max": mx,
        "mean": statistics.mean(data),
        "median": statistics.median(data),
        "std": statistics.pstdev(data),
        "p95": sug.get("p95") if sug else None,
        "p99": sug.get("p99") if sug else None,
        "candidate_fixed_max": sug.get("candidate") if sug else None
    }
    summary_path = OUT / "analysis_summary.json"
    with open(summary_path, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, ensure_ascii=False, indent=2)
    print("Wrote analysis summary to", summary_path)

    print("\nRecommendation:")
    if sug["max"] <= 20:
        print("- Scores are small-range (<=20). Consider fixed MAX_RULE_SCORE = {} or dynamic min-max.".format(sug["candidate"]))
    else:
        print("- If you need stable cross-repo scale, pick fixed MAX_RULE_SCORE = {}.".format(sug["candidate"]))
        print("- Otherwise, use dynamic min-max normalization (recommended if you won't pick a stable cap).")

if __name__ == "__main__":
    main()
