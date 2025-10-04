# compute_rule_signals.py
"""
Compute deterministic rule-based signals for saved commit JSONs.

Input:
  - <BASE_DATA_DIR>/commits/{sha}.json  (produced by get_commit_details.py)

Output:
  - <BASE_DATA_DIR>/signals/{sha}.signals.json  (per-commit signals + computed rule_score + placeholders)
  - <BASE_DATA_DIR>/signals/commit_signals_index.csv (summary CSV)
Notes:
  - This script computes rule-based signals and a weighted rule_score (0..100).
  - Embedding and LLM signals are left as placeholders to be filled by downstream steps.
  - Per user request, we set should_call_llm=True for all commits (so LLM will be invoked later).
"""

import os
import re
import json
import csv
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base dir for all data (set by orchestrator via BASE_DATA_DIR env var, default "data")
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "data")

# Directories (adjust if needed)
COMMITS_DIR = Path(BASE_DATA_DIR) / "commits"
OUT_DIR = Path(BASE_DATA_DIR) / "signals"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_INDEX = OUT_DIR / "commit_signals_index.csv"

# ----------------- CONFIG (easy to edit) -----------------
# Task descriptor (set via env TASK_DESC or edit here)
TASK_DESC = os.getenv("TASK_DESC", "").strip()  # e.g., "Build a credit card manager - API + frontend + tests"

# Rule weights (sum to 1.0 ideally for interpretability)
RULE_WEIGHTS = {
    "direct_ref": 0.30,       # commit/PR references ticket id / task id explicitly
    "path_overlap": 0.25,     # changed files overlap with task keywords / modules
    "tests_present": 0.10,    # added/modified tests
    "nature_of_change": 0.15, # heuristic about size / feature-likeness
    "msg_keyword_match": 0.10,# keywords present in commit message
    "reviewer_signal": 0.05,  # PR labels / reviewer comments (not available now but placeholder)
    "docs_present": 0.03,     # docs changed
    "ci_present": 0.02        # CI/infra changes (negative-ish but small positive here)
}

# Embedding + LLM weights (placeholders — used later when those signals are available)
EMBEDDING_WEIGHT = 0.20   # portion of total weight you intend to give to embeddings later
LLM_WEIGHT = 0.50         # portion of total weight you intend to give to LLM later
# Note: these are conceptual. Final scoring will combine rule_score, semantic_sim, llm_signal according to your chosen total weighting.

# Confidence thresholds for rule_score (0..100)
CONFIDENCE_HIGH = 80
CONFIDENCE_MED = 50

# Per-request policy: call LLM later for every commit (you requested LLM to be applied compulsorily later)
ALWAYS_CALL_LLM = True

# Regex / patterns
TICKET_RE = re.compile(r'\b(?:fixes|refs|closes|implements|resolves)\s*(?:#|[A-Z]+-\d+)?\d*\b', re.I)
TEST_PAT = re.compile(r'(^|/)(test_|__tests__|spec|tests/)', re.I)
DOCS_PAT = re.compile(r'(^|/)(README|docs/|docs/.*\.md)', re.I)
CI_PAT = re.compile(r'(^|/)(\.github/|workflows/|ci/)', re.I)

# ----------------- utility functions -----------------
def extract_task_keywords(task):
    """Return a list of keywords from task descriptor (simple tokenization)."""
    if not task:
        return []
    toks = re.split(r'[^a-zA-Z0-9]+', task.lower())
    toks = [t for t in toks if len(t) >= 3]
    # de-duplicate preserving order
    seen = set()
    out = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out

TASK_KEYWORDS = extract_task_keywords(TASK_DESC)

def load_commit_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def detect_ticket_ref(text):
    return 1 if text and TICKET_RE.search(text) else 0

def detect_tests(files_list):
    return 1 if any(TEST_PAT.search(p) for p in files_list) else 0

def detect_docs(files_list):
    return 1 if any(DOCS_PAT.search(p) for p in files_list) else 0

def detect_ci(files_list):
    return 1 if any(CI_PAT.search(p) for p in files_list) else 0

def compute_path_overlap(files_list, keywords):
    """
    Fraction of changed files that contain any task keyword in their path.
    Returns 0..1.
    """
    if not keywords or not files_list:
        return 0.0
    hit = 0
    for p in files_list:
        pl = p.lower()
        for kw in keywords:
            if kw in pl:
                hit += 1
                break
    return round(hit / len(files_list), 3)

def nature_of_change_score(stats, files_list):
    """
    Heuristic mapping of change size to a 0..1 score.
    Uses additions+deletions and file patterns.
    """
    if not stats:
        return 0.1
    total = stats.get("additions", 0) + stats.get("deletions", 0)
    # heuristics (tune as needed)
    if total >= 200:
        return 1.0
    if total >= 50:
        return 0.8
    if total >= 10:
        return 0.5
    if detect_docs(files_list):
        return 0.1
    if detect_ci(files_list):
        return 0.05
    return 0.2

def compute_rule_score(signals, weights):
    """
    Combine normalized signals into a rule_score (0..100).
    Signals expected numeric in 0..1 (some are ints 0/1).
    weights is a dict mapping same keys to fraction weights summing to <=1.0.
    """
    total = 0.0
    for k, w in weights.items():
        val = signals.get(k, 0)
        # ensure numeric
        try:
            v = float(val)
        except Exception:
            v = 0.0
        total += w * v
    # scale 0..1 -> 0..100
    return round(total * 100, 2)

def determine_confidence(rule_score):
    if rule_score >= CONFIDENCE_HIGH:
        return "High"
    if rule_score >= CONFIDENCE_MED:
        return "Medium"
    return "Low"

# ----------------- main processing -----------------
def extract_file_list(commit_json):
    return [f.get("filename") for f in commit_json.get("files", []) if f.get("filename")]

def compute_signals_for_commit(commit_json):
    files = extract_file_list(commit_json)
    msg = commit_json.get("commit_message") or ""
    msg_lower = (msg or "").lower()

    signals = {}
    signals["sha"] = commit_json.get("sha")
    signals["author"] = commit_json.get("author", {}).get("name") or commit_json.get("author", {}).get("login") or "unknown"
    signals["html_url"] = commit_json.get("html_url")
    signals["commit_message"] = msg

    # Deterministic rule signals (0/1 or normalized 0..1)
    signals["direct_ref"] = detect_ticket_ref(msg)
    signals["tests_present"] = detect_tests(files)
    signals["docs_present"] = detect_docs(files)
    signals["ci_present"] = detect_ci(files)
    signals["num_files_changed"] = len(files)
    signals["lines_added"] = commit_json.get("stats", {}).get("additions", 0)
    signals["lines_deleted"] = commit_json.get("stats", {}).get("deletions", 0)
    signals["nature_of_change"] = nature_of_change_score(commit_json.get("stats", {}), files)

    # path overlap and message keyword match (based on TASK_DESC)
    if TASK_KEYWORDS:
        signals["path_overlap"] = compute_path_overlap(files, TASK_KEYWORDS)
        signals["msg_keyword_match"] = int(any(kw in msg_lower for kw in TASK_KEYWORDS))
    else:
        signals["path_overlap"] = 0.0
        signals["msg_keyword_match"] = 0

    # placeholder for reviewer signal (train later / fill from PR metadata)
    signals["reviewer_signal"] = 0.0

    # Embedding and LLM placeholders (to be filled in later pipeline)
    signals["semantic_sim"] = None     # numeric 0..1 once embeddings are computed
    signals["llm_verdict"] = None      # e.g., "Yes"/"Maybe"/"No"
    signals["llm_confidence"] = None   # numeric 0..1 assigned by LLM
    signals["llm_signal"] = None       # numeric 0..1 (verdict mapped * confidence) to use in scoring

    # compute rule_score now (based only on rule signals)
    rule_score = compute_rule_score(signals, RULE_WEIGHTS)
    signals["rule_score"] = rule_score
    signals["rule_confidence"] = determine_confidence(rule_score)

    # Decision flag for LLM: per-user instruction, we call LLM later for all commits.
    signals["should_call_llm"] = True if ALWAYS_CALL_LLM else (signals["rule_confidence"] == "Low")

    return signals

def main():
    commit_files = []
    if COMMITS_DIR.exists():
        commit_files = sorted(COMMITS_DIR.glob("*.json"))
    else:
        print(f"[WARN] Commits dir {COMMITS_DIR} does not exist. Nothing to process.")
    print(f"Found {len(commit_files)} commit JSONs in {COMMITS_DIR}")
    rows = []
    for p in commit_files:
        commit_json = load_commit_json(p)
        sig = compute_signals_for_commit(commit_json)

        out_file = OUT_DIR / f"{sig['sha']}.signals.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(sig, f, ensure_ascii=False, indent=2)

        # prepare CSV row (compact)
        rows.append({
            "sha": sig["sha"],
            "author": sig["author"],
            "lines_added": sig["lines_added"],
            "lines_deleted": sig["lines_deleted"],
            "num_files_changed": sig["num_files_changed"],
            "direct_ref": sig["direct_ref"],
            "tests_present": sig["tests_present"],
            "path_overlap": sig["path_overlap"],
            "msg_keyword_match": sig["msg_keyword_match"],
            "rule_score": sig["rule_score"],
            "rule_confidence": sig["rule_confidence"],
            "should_call_llm": sig["should_call_llm"],
            "commit_message": (sig["commit_message"] or "").splitlines()[0]
        })

    # write CSV index
    if rows:
        fieldnames = list(rows[0].keys())
        with open(CSV_INDEX, "w", newline="", encoding="utf-8") as csvf:
            writer = csv.DictWriter(csvf, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"Wrote {len(rows)} signal files and index to {OUT_DIR}")
    else:
        print("No commits found to process.")

if __name__ == "__main__":
    main()
