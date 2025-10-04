# compute_final_scores.py
"""
Combine rule scores, semantic similarity (embeddings), and LLM outputs into final per-commit
and per-person scores. Write reports under <BASE_DATA_DIR>/report and <BASE_DATA_DIR>/final_output.

This script expects the per-commit signals *.signals.json files to exist in
<BASE_DATA_DIR>/signals. It will update them with final combined scores and also
create a per-person summary JSON and CSV.

Usage:
  python compute_final_scores.py
  python compute_final_scores.py --max-rule 60 --llm-weight 0.45 --emb-weight 0.35
"""

import os
import json
import math
import csv
import argparse
import subprocess
import shutil
import platform
import time
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base dirs
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "data")
SIGNALS_DIR = Path(BASE_DATA_DIR) / "signals"
REPORT_DIR = Path(BASE_DATA_DIR) / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_DIR = Path(BASE_DATA_DIR) / "final_output"
FINAL_DIR.mkdir(parents=True, exist_ok=True)

PEOPLE_DIR = Path(BASE_DATA_DIR) / "people"
PEOPLE_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_SUM = REPORT_DIR / "analysis_summary.json"

# === DEFAULT WEIGHTS (restored to your requested values) ===
DEFAULT_LLM_WEIGHT = float(os.getenv("LLM_WEIGHT", "0.45"))   # LLM weight default 0.45
DEFAULT_EMB_WEIGHT = float(os.getenv("EMBEDDING_WEIGHT", "0.35"))  # Embeddings default 0.35
DEFAULT_RULE_WEIGHT = float(os.getenv("RULE_WEIGHT", "0.20"))  # Rule default 0.20

# LLM / Ollama settings
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "30"))  # seconds per person (we ensure minimum in call)

# Resolve OLLAMA_CLI robustly (like llm_inference)
_env_cli = os.getenv("OLLAMA_CLI", "").strip()
OLLAMA_CLI = None
if _env_cli:
    if os.path.isabs(_env_cli):
        if Path(_env_cli).exists():
            OLLAMA_CLI = _env_cli
    else:
        found = shutil.which(_env_cli)
        if found:
            OLLAMA_CLI = found

if OLLAMA_CLI is None:
    found = shutil.which("ollama")
    if found:
        OLLAMA_CLI = found

if OLLAMA_CLI is None:
    if platform.system() == "Windows":
        up = os.environ.get("USERPROFILE", r"C:\Users\Default")
        candidate = os.path.join(up, "AppData", "Local", "Programs", "Ollama", "ollama.exe")
        if Path(candidate).exists():
            OLLAMA_CLI = candidate
    else:
        candidate = "/usr/local/bin/ollama"
        if Path(candidate).exists():
            OLLAMA_CLI = candidate

if OLLAMA_CLI is None:
    OLLAMA_CLI = "ollama"

print(f"[DEBUG] Resolved OLLAMA_CLI -> {OLLAMA_CLI!r} (platform={platform.system()})")

# ---------- Utilities ----------
def load_signals():
    files = sorted(SIGNALS_DIR.glob("*.signals.json"))
    signals = []
    for p in files:
        try:
            j = json.load(open(p, "r", encoding="utf-8"))
            signals.append(j)
        except Exception as e:
            print(f"[WARN] Failed to load signal file {p}: {e}")
    return signals

def safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default

def normalize_rule_score(rule_score, mode="fixed", fixed_max=60.0, observed_min=0.0, observed_max=100.0):
    # rule_score expected in 0..100 scale (as produced by compute_rule_signals)
    if mode == "fixed":
        denom = fixed_max if fixed_max > 0 else 1.0
        return max(0.0, min(1.0, rule_score / denom))
    else:
        # dynamic min-max
        rng = observed_max - observed_min if observed_max > observed_min else 1.0
        return max(0.0, min(1.0, (rule_score - observed_min) / rng))

# Robust person-level LLM call (utf-8 + replace, and at least 60s timeout)
def call_person_llm(person_summary, timeout=LLM_TIMEOUT):
    """
    Call Ollama CLI to ask for a manager-friendly verdict for a person.
    Returns (verdict_dict_or_None, raw_output_or_None)
    """
    prompt = (
        "You are a helpful manager assistant. Given the following person summary JSON, "
        "output a short JSON object {\"summary\":\"...\",\"advice\":\"...\"} and nothing else.\n\n"
        f"{json.dumps(person_summary, ensure_ascii=False, indent=2)}\n\n"
    )
    cmd = [OLLAMA_CLI, "run", OLLAMA_MODEL]
    try:
        r = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(timeout, 60)
        )
        if r.returncode != 0:
            raise RuntimeError(f"Ollama returned non-zero code {r.returncode}: {r.stderr.strip()}")
        out = r.stdout.strip()
        # attempt to extract JSON object
        start = out.find("{")
        end = out.rfind("}")
        if start == -1 or end == -1:
            return None, out
        try:
            parsed = json.loads(out[start:end+1])
            return parsed, out
        except Exception:
            return None, out
    except FileNotFoundError:
        raise RuntimeError(f"OLLAMA CLI not found at '{OLLAMA_CLI}'. Ensure ollama is installed and on PATH.")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Person LLM call timed out.")
    except Exception as e:
        raise RuntimeError(str(e))

def write_person_reports(people, out_path_json, out_path_csv):
    # write JSON
    with open(out_path_json, "w", encoding="utf-8") as f:
        json.dump({"people": people, "meta": {"n_commits": sum(len(p.get("top_commits", [])) for p in people), "n_people": len(people)}}, f, ensure_ascii=False, indent=2)
    # CSV summary
    with open(out_path_csv, "w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["author", "score", "status", "confidence", "top_sha_1", "top_sha_2", "top_sha_3"])
        for p in people:
            tops = [c.get("sha") for c in p.get("top_commits", [])][:3]
            while len(tops) < 3:
                tops.append("")
            w.writerow([p.get("author"), p.get("score"), p.get("status"), p.get("confidence"), tops[0], tops[1], tops[2]])

def aggregate_by_person(signals, llm_weight, emb_weight, rule_weight, max_rule_cap=60.0):
    # compute combined commit score = weighted(rule_norm, semantic_sim, llm_signal)
    rule_values = [safe_float(s.get("rule_score", 0.0)) for s in signals]
    obs_min = min(rule_values) if rule_values else 0.0
    obs_max = max(rule_values) if rule_values else 100.0

    commit_scores = []
    for s in signals:
        r = safe_float(s.get("rule_score", 0.0))
        rn = normalize_rule_score(r, mode="fixed", fixed_max=max_rule_cap, observed_min=obs_min, observed_max=obs_max)
        emb = safe_float(s.get("semantic_sim", 0.0))
        llm_sig = safe_float(s.get("llm_signal", 0.0))
        combined = rule_weight * rn + emb_weight * emb + llm_weight * llm_sig
        commit_score = round(combined * 100.0, 2)
        s["commit_score"] = commit_score
        s["combined_components"] = {"rule_norm": rn, "emb": emb, "llm": llm_sig}
        commit_scores.append(s)

    # aggregate per author
    persons = {}
    for s in commit_scores:
        author = s.get("author") or s.get("commit_author") or "unknown"
        if author not in persons:
            persons[author] = {"author": author, "commits": [], "score_sum": 0.0}
        persons[author]["commits"].append(s)
        persons[author]["score_sum"] += s.get("commit_score", 0.0)

    people = []
    for author, info in persons.items():
        commits = sorted(info["commits"], key=lambda x: x.get("commit_score", 0.0), reverse=True)
        avg = (info["score_sum"] / len(info["commits"])) if info["commits"] else 0.0
        # thresholds (tweak as needed)
        if avg >= 70:
            status = "Safe"
        elif avg >= 40:
            status = "Watch"
        else:
            status = "Warning"
        # confidence heuristic
        conf = "Low"
        if any(c.get("llm_signal") for c in commits):
            conf = "High"
        elif any(c.get("semantic_sim") for c in commits):
            conf = "Medium"

        person_obj = {
            "author": author,
            "score": round(avg, 2),
            "status": status,
            "confidence": conf,
            "top_commits": [{
                "sha": c.get("sha"),
                "html_url": c.get("html_url"),
                "impact": round(c.get("lines_added", 0) + c.get("lines_deleted", 0), 2),
                "commit_score": c.get("commit_score"),
                "combined_influence": round((c.get("commit_score",0) * (c.get("lines_added",0)+c.get("lines_deleted",0))), 4),
                "llm_summary": c.get("llm_summary"),
                "llm_rationale": c.get("llm_rationale"),
                "semantic_sim": c.get("semantic_sim"),
                "rule_score": c.get("rule_score"),
                "title": (c.get("commit_message") or "").splitlines()[0] if c.get("commit_message") else ""
            } for c in commits[:5]]
        }
        people.append(person_obj)
    return people

def write_individual_person_files(people, out_dir: Path):
    """
    Write one JSON file per person into out_dir.
    Filenames are sanitized from author names.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for p in people:
        author = p.get("author") or "unknown"
        safe_name = re.sub(r"[^\w\-\._]", "_", author).strip("_")
        fname = f"{safe_name}.json" if safe_name else "unknown.json"
        path = out_dir / fname
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(p, f, ensure_ascii=False, indent=2)
            written.append(str(path))
        except Exception as e:
            print(f"[WARN] Failed to write person file {path}: {e}")
    if written:
        print(f"[INFO] Wrote {len(written)} individual person file(s) to {out_dir}")
    else:
        print(f"[INFO] No individual person files were written to {out_dir}")

# ---------- main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rule", type=float, default=None, help="Fixed max rule score cap (0..100). If not provided, uses analysis_summary candidate.")
    parser.add_argument("--llm-weight", type=float, default=None, help="LLM weight (fraction).")
    parser.add_argument("--emb-weight", type=float, default=None, help="Embedding weight (fraction).")
    args = parser.parse_args()

    # load signals
    signals = load_signals()
    if not signals:
        print("[WARN] No signals found. Exiting.")
        return

    # load analysis summary if present (try both keys that might be present)
    candidate_fixed = None
    if ANALYSIS_SUM.exists():
        try:
            summed = json.load(open(ANALYSIS_SUM, "r", encoding="utf-8"))
            candidate_fixed = summed.get("candidate_fixed_max") or summed.get("candidate") or summed.get("candidate_fixed") or None
        except Exception:
            candidate_fixed = None

    max_rule_cap = args.max_rule if args.max_rule is not None else (candidate_fixed if candidate_fixed is not None else 60.0)

    # determine weights: use CLI overrides if present, otherwise defaults above
    llm_w = args.llm_weight if args.llm_weight is not None else DEFAULT_LLM_WEIGHT
    emb_w = args.emb_weight if args.emb_weight is not None else DEFAULT_EMB_WEIGHT

    # compute rule weight as remainder (so default RULE_WEIGHT is used only if no overrides)
    # If user passed both llm and emb as CLI args, rule_w = 1 - (llm+emb)
    # If user passed neither, we will have defaults so rule_w = 1 - (llm+emb) which equals DEFAULT_RULE_WEIGHT
    rule_w = 1.0 - (llm_w + emb_w)
    # If negative (i.e., llm+emb > 1), scale llm & emb proportionally and set rule=0
    if rule_w < 0.0:
        total = llm_w + emb_w
        if total > 0:
            scale = 1.0 / total
            llm_w *= scale
            emb_w *= scale
        rule_w = 0.0

    # debug weights
    print(f"[INFO] Using weights (final): LLM={llm_w:.3f}, EMB={emb_w:.3f}, RULE={rule_w:.3f}. max_rule_cap={max_rule_cap}")

    # aggregate people
    people = aggregate_by_person(signals, llm_w, emb_w, rule_w, max_rule_cap=max_rule_cap)

    # optionally call Ollama to get manager-friendly verdicts per person
    for p in people:
        try:
            verdict, raw = call_person_llm(p)
            if verdict:
                p["manager_verdict"] = verdict
            else:
                p["manager_verdict"] = {"summary": f"Score {p['score']}, status {p['status']}.", "advice": "No additional LLM verdict available."}
        except Exception as e:
            # log warning and fallback
            print(f"[WARN] Person verdict LLM failed for {p.get('author')}: {e}")
            p["manager_verdict"] = {"summary": f"Score {p['score']}, status {p['status']}.", "advice": "No LLM verdict (fallback)."}

    # Write outputs
    out_json = FINAL_DIR / "final_report.json"
    out_csv = FINAL_DIR / "final_report_summary.csv"
    write_person_reports(people, out_json, out_csv)
    print(f"[INFO] Wrote final report to {out_json} and CSV summary to {out_csv}")

    # update individual signals with final commit_score
    for s in signals:
        try:
            path = SIGNALS_DIR / f"{s['sha']}.signals.json"
            json.dump(s, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[WARN] Failed to update signal file {path}: {e}")

    # Write individual person files
    try:
        write_individual_person_files(people, PEOPLE_DIR)
    except Exception as e:
        print(f"[WARN] Failed to write individual person files: {e}")

if __name__ == "__main__":
    main()
