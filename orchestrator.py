#!/usr/bin/env python3
"""
orchestrator.py

Run the full pipeline in order for a given GitHub repository,
writing all outputs under data/{owner}_{repo}/...

Usage:
  python orchestrator.py --owner <owner> --repo <repo> [--since YYYY-MM-DD] [--until YYYY-MM-DD]
"""

import sys
import os
import argparse
from pathlib import Path
import importlib
import datetime
import time
from tqdm import tqdm

# --- helper to ensure modules import from repo root ---
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

# Modules we will call (existing files in repo)
MODULE_NAMES = [
    "get_commit_details",
    "compute_rule_signals",
    "embed_commits",
    "llm_inference",
    "analyze_rule_scores",
    "compute_final_scores",
]

def iso_z(date_str):
    """Convert YYYY-MM-DD to ISO with Z or return '' if empty/None"""
    if not date_str:
        return ""
    # allow YYYY-MM-DD or already ISO
    try:
        dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
        return dt.isoformat() + "Z"
    except Exception:
        # if user provided full ISO already, return as-is
        return date_str

def ensure_dirs(base):
    base = Path(base)
    paths = {
        "commits": base / "commits",
        "signals": base / "signals",
        "embeddings": base / "embeddings",
        "llm": base / "llm",
        "report": base / "report",
        "final_output": base / "final_output",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths

# (Monkeypatch functions left in place; after setting env they are optional/redundant but harmless.)
def monkeypatch_get_commit_details(mod, owner, repo, since_iso, until_iso, repo_base):
    """
    Set module-level variables in get_commit_details so it writes to repo-specific folder
    (kept as a fallback; modules should now respect BASE_DATA_DIR env).
    """
    # set owner/repo and date range as module attributes (fallback)
    try:
        setattr(mod, "OWNER", owner)
        setattr(mod, "REPO", repo)
    except Exception:
        pass

    # set SINCE/UNTIL if provided
    if since_iso:
        try:
            setattr(mod, "SINCE", since_iso)
        except Exception:
            pass
    if until_iso:
        try:
            setattr(mod, "UNTIL", until_iso)
        except Exception:
            pass

    # fallback output dir / csv path to repo-specific (shouldn't be needed if modules read BASE_DATA_DIR)
    out_commits = str(repo_base / "commits")
    csv_path = str(repo_base / "commit_index.csv")
    try:
        setattr(mod, "OUT_DIR", out_commits)
        setattr(mod, "CSV_PATH", csv_path)
    except Exception:
        pass

    Path(out_commits).mkdir(parents=True, exist_ok=True)

def monkeypatch_compute_rule_signals(mod, repo_base):
    try:
        setattr(mod, "COMMITS_DIR", Path(repo_base) / "commits")
        setattr(mod, "OUT_DIR", Path(repo_base) / "signals")
        setattr(mod, "CSV_INDEX", Path(repo_base) / "signals" / "commit_signals_index.csv")
    except Exception:
        pass
    Path(repo_base / "signals").mkdir(parents=True, exist_ok=True)

def monkeypatch_embed_commits(mod, repo_base):
    try:
        setattr(mod, "COMMITS_SIGNALS_DIR", Path(repo_base) / "signals")
        setattr(mod, "EMB_CACHE_DIR", Path(repo_base) / "embeddings")
    except Exception:
        pass
    Path(repo_base / "signals").mkdir(parents=True, exist_ok=True)
    Path(repo_base / "embeddings").mkdir(parents=True, exist_ok=True)

    # wrap build_commit_summary if present (fallback)
    if hasattr(mod, "build_commit_summary"):
        original = mod.build_commit_summary
        def wrapped_build_commit_summary(signal_json, comm_json_path=None):
            sha = signal_json.get("sha")
            repo_commit_path = Path(repo_base) / "commits" / f"{sha}.json"
            if repo_commit_path.exists():
                try:
                    return original(signal_json, comm_json_path=str(repo_commit_path))
                except Exception:
                    return original(signal_json)
            else:
                return original(signal_json)
        mod.build_commit_summary = wrapped_build_commit_summary

def monkeypatch_llm_inference(mod, repo_base):
    try:
        setattr(mod, "SIGNALS_DIR", Path(repo_base) / "signals")
        setattr(mod, "LLM_CACHE_DIR", Path(repo_base) / "llm")
    except Exception:
        pass
    Path(repo_base / "llm").mkdir(parents=True, exist_ok=True)

    if hasattr(mod, "build_commit_data"):
        original = mod.build_commit_data
        def wrapped_build_commit_data(signals_json):
            # fallback wrapper; modules should already read BASE_DATA_DIR so this is optional
            return original(signals_json)
        mod.build_commit_data = wrapped_build_commit_data

def monkeypatch_analyze_rule_scores(mod, repo_base):
    try:
        setattr(mod, "SIGNALS_DIR", Path(repo_base) / "signals")
        setattr(mod, "OUT", Path(repo_base) / "report")
    except Exception:
        pass
    Path(repo_base / "report").mkdir(parents=True, exist_ok=True)

def monkeypatch_compute_final_scores(mod, repo_base):
    try:
        setattr(mod, "SIGNALS_DIR", Path(repo_base) / "signals")
        setattr(mod, "REPORT_DIR", Path(repo_base) / "report")
        setattr(mod, "FINAL_DIR", Path(repo_base) / "final_output")
        setattr(mod, "ANALYSIS_SUM", Path(repo_base) / "report" / "analysis_summary.json")
    except Exception:
        pass
    Path(repo_base / "report").mkdir(parents=True, exist_ok=True)
    Path(repo_base / "final_output").mkdir(parents=True, exist_ok=True)

def run_module_main(mod):
    """
    Run a module's main() safely: reset argv so argparse inside modules won't break.
    """
    saved_argv = sys.argv[:]
    sys.argv = [mod.__file__]
    try:
        if hasattr(mod, "main"):
            mod.main()
        else:
            raise RuntimeError(f"Module {mod.__name__} has no main()")
    finally:
        sys.argv = saved_argv

def orchestrate(owner, repo, since, until):
    owner_repo = f"{owner}_{repo}"
    repo_base = Path("data") / owner_repo
    print(f"[INFO] Preparing data directory for repo: {owner_repo} -> {repo_base}")
    paths = ensure_dirs(repo_base)

    # --- set canonical env vars BEFORE importing pipeline modules ---
    os.environ["BASE_DATA_DIR"] = str(repo_base)
    os.environ["GITHUB_OWNER"] = owner
    os.environ["GITHUB_REPO"] = repo
    # place ISO dates in env so modules reading SINCE/UNTIL will see them
    since_iso = iso_z(since)
    until_iso = iso_z(until)
    if since_iso:
        os.environ["SINCE"] = since_iso
    if until_iso:
        os.environ["UNTIL"] = until_iso

    print(f"[INFO] Set BASE_DATA_DIR={os.environ['BASE_DATA_DIR']}")
    if since_iso or until_iso:
        print(f"[INFO] Date range SINCE={os.environ.get('SINCE','(none)')} UNTIL={os.environ.get('UNTIL','(none)')}")

    # import modules now (they will pick up BASE_DATA_DIR and GITHUB_* env vars)
    loaded = {}
    for name in MODULE_NAMES:
        try:
            mod = importlib.import_module(name)
            loaded[name] = mod
        except Exception as e:
            print(f"[ERROR] Failed to import module {name}: {e}")
            raise

    # Monkeypatch modules as a fallback (these are now optional / safe)
    monkeypatch_get_commit_details(loaded["get_commit_details"],
                                  owner, repo,
                                  since_iso, until_iso,
                                  repo_base)

    monkeypatch_compute_rule_signals(loaded["compute_rule_signals"], repo_base)
    monkeypatch_embed_commits(loaded["embed_commits"], repo_base)
    monkeypatch_llm_inference(loaded["llm_inference"], repo_base)
    monkeypatch_analyze_rule_scores(loaded["analyze_rule_scores"], repo_base)
    monkeypatch_compute_final_scores(loaded["compute_final_scores"], repo_base)

    # Pipeline steps in order
    steps = [
        ("Fetch commit details", loaded["get_commit_details"]),
        ("Compute rule signals", loaded["compute_rule_signals"]),
        ("Build embeddings", loaded["embed_commits"]),
        ("LLM inference", loaded["llm_inference"]),
        ("Analyze rule score distribution", loaded["analyze_rule_scores"]),
        ("Compute final scores & reports", loaded["compute_final_scores"]),
    ]

    print("[INFO] Starting pipeline:")
    pbar = tqdm(total=len(steps), desc="Pipeline progress", unit="step")
    start_time = time.time()
    for label, mod in steps:
        print(f"\n--- Step: {label} ---")
        try:
            # run module main (resets argv inside)
            run_module_main(mod)
        except Exception as e:
            print(f"[ERROR] Step '{label}' failed: {e}")
            # stop pipeline on error
            pbar.close()
            raise
        pbar.update(1)
    pbar.close()
    elapsed = time.time() - start_time
    print(f"\n[INFO] Pipeline finished for {owner_repo} in {elapsed:.1f}s")
    print(f"[INFO] Outputs saved under: {repo_base.resolve()}")

def main():
    parser = argparse.ArgumentParser(description="Orchestrate the full repo->signals->embeddings->LLM->report pipeline")
    parser.add_argument("--owner", required=True, help="GitHub owner/org (e.g. jsvine)")
    parser.add_argument("--repo", required=True, help="GitHub repo name (e.g. pdfplumber)")
    parser.add_argument("--since", default="", help="Start date (YYYY-MM-DD) or leave empty")
    parser.add_argument("--until", default="", help="End date (YYYY-MM-DD) or leave empty")
    args = parser.parse_args()

    # quick check: ensure GITHUB_TOKEN exists
    from dotenv import load_dotenv
    load_dotenv()
    if not os.getenv("GITHUB_TOKEN"):
        print("[ERROR] GITHUB_TOKEN not found in environment/.env. Aborting.")
        sys.exit(1)

    orchestrate(args.owner, args.repo, args.since, args.until)

if __name__ == "__main__":
    main()

#python orchestrator.py --owner NanoNets --repo docext --since 2025-06-11 --until 2025-06-12