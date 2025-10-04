# llm_inference.py
"""
Call local Ollama (CLI) to run gemma3:4b on each saved commit signal and update signals JSONs.

Usage:
  python llm_inference.py            # run for all commits flagged should_call_llm
  python llm_inference.py --sha <sha>  # run for a single commit
  python llm_inference.py --test      # run first 1 commit only (quick)
"""

import os
import json
import subprocess
import argparse
import time
import shutil
import platform
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Base directory for all data (set by orchestrator via BASE_DATA_DIR env var, default "data")
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "data")

SIGNALS_DIR = Path(BASE_DATA_DIR) / "signals"
LLM_CACHE_DIR = Path(BASE_DATA_DIR) / "llm"
LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")   # fallback to gemma3:4b

# Resolve OLLAMA_CLI robustly:
_env_cli = os.getenv("OLLAMA_CLI", "").strip()
OLLAMA_CLI = None
if _env_cli:
    # If env supplied, prefer it if executable exists
    if os.path.isabs(_env_cli):
        if Path(_env_cli).exists():
            OLLAMA_CLI = _env_cli
    else:
        # If it's a bare name or relative path, try which
        found = shutil.which(_env_cli)
        if found:
            OLLAMA_CLI = found

# If still not found, try shutil.which("ollama")
if OLLAMA_CLI is None:
    found = shutil.which("ollama")
    if found:
        OLLAMA_CLI = found

# Platform-specific common install paths (only use if file exists)
if OLLAMA_CLI is None:
    if platform.system() == "Windows":
        # typical Windows installer path (use USERPROFILE)
        up = os.environ.get("USERPROFILE", r"C:\Users\Default")
        candidate = os.path.join(up, "AppData", "Local", "Programs", "Ollama", "ollama.exe")
        if Path(candidate).exists():
            OLLAMA_CLI = candidate
    else:
        candidate = "/usr/local/bin/ollama"
        if Path(candidate).exists():
            OLLAMA_CLI = candidate

# Final fallback to just "ollama" (so subprocess will error with FileNotFoundError and we catch it)
if OLLAMA_CLI is None:
    OLLAMA_CLI = "ollama"

# Debug print of resolved binary
print(f"[DEBUG] Resolved OLLAMA_CLI -> {OLLAMA_CLI!r} (platform={platform.system()})")

# Prompt template: ask model to return strict JSON
PROMPT_TEMPLATE = """
You are an evaluation model. Respond ONLY with a valid JSON object and nothing else.

The JSON must have exactly these keys:
- "summary": a one-line factual summary of the commit
- "rationale": one short justification sentence
- "probability": a number between 0.0 and 1.0 expressing how strongly this commit supports/implements the task

Example format:
{{
  "summary": "Added login API endpoint",
  "rationale": "Implements backend endpoint supporting the authentication feature",
  "probability": 0.82
}}

Now evaluate this commit against the task: "{task}"

Commit data:
{commit_data}
"""
STRICT_PROMPT_TEMPLATE = """
Output ONLY a JSON object like this: {{"summary":"...","rationale":"...","probability":0.0}}
Now evaluate this commit against the task "{task}" with commit data below:
{commit_data}
"""

# How many seconds to wait between calls (tune if you see problems)
SLEEP_BETWEEN = float(os.getenv("SLEEP_BETWEEN", "0.25"))


def build_commit_data(signals_json):
    """Create a compact commit data text: commit message + filenames + first patch excerpts."""
    sha = signals_json.get("sha")
    msg = signals_json.get("commit_message", "")
    commit_json_path = Path(BASE_DATA_DIR) / "commits" / f"{sha}.json"
    files = []
    patches = []
    if commit_json_path.exists():
        try:
            cj = json.load(open(commit_json_path, "r", encoding="utf-8"))
            files = [fi.get("filename") for fi in cj.get("files", []) if fi.get("filename")]
            for fi in cj.get("files", []):
                pe = fi.get("patch_excerpt") or fi.get("patch")
                if pe:
                    # keep only first ~400 chars per file to limit prompt size
                    patches.append(pe[:400])
        except Exception as e:
            print(f"[WARN] Failed to read commit JSON {commit_json_path}: {e}")
    else:
        # fallback: try to read filenames from signals_json itself
        files = signals_json.get("files", []) or []
        if isinstance(files, list) and files and isinstance(files[0], dict):
            files = [fi.get("filename") for fi in files if fi.get("filename")]

    files_str = ", ".join(files[:10])  # limit number of filenames shown
    patch_text = "\n\n".join(patches[:3])  # show up to 3 patch excerpts
    commit_data = f"COMMIT_MSG: {msg}\nFILES: {files_str}\nPATCH_EXCERPTS:\n{patch_text}"
    return commit_data


def call_ollama_cli(prompt_text, timeout=120):
    """
    Call ollama run MODEL and pass prompt via stdin (no shell quoting).
    Returns stdout text.
    """
    cmd = [OLLAMA_CLI, "run", MODEL]
    try:
        # use subprocess with list-args and pass prompt on stdin (text mode)
        result = subprocess.run(
            cmd,
            input=prompt_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout
        )
        if result.returncode != 0:
            raise RuntimeError(f"Ollama CLI returned code {result.returncode}: {result.stderr.strip()}")
        return result.stdout.strip()
    except FileNotFoundError:
        raise RuntimeError(f"OLLAMA CLI not found at '{OLLAMA_CLI}'. Ensure ollama is installed and on PATH.")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Ollama call timed out.")


def extract_json_from_text(text):
    """
    Attempt to find a JSON object within text. Returns dict or None.
    """
    # naive but practical: find first '{' and last '}' and try json.loads
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = text[start:end+1]
    try:
        return json.loads(candidate)
    except Exception:
        return None


def process_one_signal_file(signal_path):
    s = json.load(open(signal_path, "r", encoding="utf-8"))
    sha = s.get("sha")
    cache_file = LLM_CACHE_DIR / f"{sha}.llm.json"
    # If cached, reuse
    if cache_file.exists():
        try:
            cached = json.load(open(cache_file, "r", encoding="utf-8"))
            s.update(cached)
            # write back updated signals JSON (idempotent)
            open(signal_path, "w", encoding="utf-8").write(json.dumps(s, ensure_ascii=False, indent=2))
            return True
        except Exception as e:
            print(f"[WARN] Failed to load llm cache {cache_file}: {e}")

    if not s.get("should_call_llm", True):
        return False

    commit_data = build_commit_data(s)
    prompt = PROMPT_TEMPLATE.format(task=os.getenv("TASK_DESC", "").strip() or "Task", commit_data=commit_data)

    try:
        # 1st attempt: original strict JSON prompt
        raw = call_ollama_cli(prompt)
        parsed = extract_json_from_text(raw)

        # If parsing failed, retry once with an even stricter prompt
        if parsed is None:
            stricter = STRICT_PROMPT_TEMPLATE.format(task=os.getenv("TASK_DESC", "").strip() or "Task", commit_data=commit_data)
            raw = call_ollama_cli(stricter)
            parsed = extract_json_from_text(raw)
    except Exception as e:
        print(f"[ERROR] Ollama call failed for {sha}: {e}")
        return False

    # If still failed to parse JSON, save raw output for debugging
    if parsed is None:
        out = {"llm_raw": raw, "llm_error_parse": True}
    else:
        # Expecting {"summary": ..., "rationale": ..., "probability": 0.0-1.0}
        prob = parsed.get("probability", parsed.get("confidence", 0.0))  # fallback if key named 'confidence'
        try:
            prob_v = float(prob) if prob is not None else 0.0
        except Exception:
            prob_v = 0.0
        prob_v = max(0.0, min(1.0, prob_v))  # clamp between 0..1

        llm_conf = round(prob_v, 4)
        llm_sig = llm_conf  # keep identical for now; preserved field for future calibration

        # build output record (keep derived verdict for UI convenience)
        out = {
            "llm_summary": parsed.get("summary"),
            "llm_rationale": parsed.get("rationale"),
            "llm_confidence": llm_conf,
            "llm_signal": llm_sig,
            "llm_verdict": "Yes" if llm_conf >= 0.8 else ("Maybe" if llm_conf >= 0.5 else "No")
        }

    # cache and update signals JSON
    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        s.update(out)
        open(signal_path, "w", encoding="utf-8").write(json.dumps(s, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"[WARN] Failed to write llm cache/update signals for {sha}: {e}")

    # polite pause
    time.sleep(SLEEP_BETWEEN)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha", help="Process single commit SHA")
    parser.add_argument("--test", action="store_true", help="Run only on first commit (quick)")
    args = parser.parse_args()

    sig_files = sorted(SIGNALS_DIR.glob("*.signals.json"))
    if args.sha:
        target = SIGNALS_DIR / f"{args.sha}.signals.json"
        if not target.exists():
            print("Signal file not found for sha:", args.sha)
            return
        t0 = time.time()
        process_one_signal_file(target)
        t1 = time.time()
        print(f"✅ Done single SHA in {t1 - t0:.1f} seconds.")
        return

    if args.test:
        sig_files = sig_files[:1]

    total = len(sig_files)
    print(f"Found {total} signal file{'s' if total!=1 else ''}. Processing...")

    start_all = time.time()
    first_time = None

    for i, sf in enumerate(tqdm(sig_files, desc="LLM inference", unit="commit")):
        t0 = time.time()
        ok = process_one_signal_file(sf)
        t1 = time.time()
        elapsed = t1 - t0

        # Capture first
        if first_time is None and ok:
            first_time = elapsed

    if total == 0:
        print("[INFO] No signal files found. Nothing to do.")
        return

    total_time = time.time() - start_all
    print(f"\n✅ LLM inference complete in {total_time:.1f} seconds (~{total_time/60:.1f} min).")
    print(f"Results cached in {LLM_CACHE_DIR}")

if __name__ == "__main__":
    main()
