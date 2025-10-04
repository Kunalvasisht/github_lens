# embed_commits.py
import os
import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Base directory for all data (can be set by orchestrator)
BASE_DATA_DIR = os.getenv("BASE_DATA_DIR", "data")

COMMITS_SIGNALS_DIR = Path(BASE_DATA_DIR) / "signals"
EMB_CACHE_DIR = Path(BASE_DATA_DIR) / "embeddings"
EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# --- Config ---
TASK_DESC = os.getenv("TASK_DESC", "Build a credit card manager - API + frontend + tests")
print(f"[INFO] Using task description: {TASK_DESC}")

SENTENCE_MODEL_NAME = os.getenv("SENTENCE_MODEL_NAME", "all-MiniLM-L6-v2")
CODE_MODEL_NAME = os.getenv("CODE_MODEL_NAME", "microsoft/codebert-base")
PATCH_EXCERPT_CHARS = int(os.getenv("PATCH_EXCERPT_CHARS", "400"))   # how much of patch to include in summary
BATCH_SIZE = int(os.getenv("EMB_BATCH_SIZE", "32"))                 # for sentence-transformers encoding

# Load models
print("Loading sentence-transformer (text) model...")
smodel = SentenceTransformer(SENTENCE_MODEL_NAME)
print("Loading code model (tokenizer + model)...")
ctoken = AutoTokenizer.from_pretrained(CODE_MODEL_NAME)
cmodel = AutoModel.from_pretrained(CODE_MODEL_NAME)
cmodel.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
cmodel.to(device)

def pooled_code_embedding(text):
    # tokenize and mean-pool last hidden state (CPU fallback)
    with torch.no_grad():
        inputs = ctoken(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = cmodel(**inputs)
        last = out.last_hidden_state  # (1, seq_len, hidden)
        # mean pool over seq_len, ignoring padding via attention_mask
        mask = inputs.get("attention_mask", None)
        if mask is not None:
            mask = mask.unsqueeze(-1)
            summed = (last * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1e-9)
            emb = (summed / denom).squeeze(0).cpu().numpy()
        else:
            emb = last.mean(dim=1).squeeze(0).cpu().numpy()
    return emb

def text_embedding_batch(texts):
    return smodel.encode(texts, batch_size=BATCH_SIZE, show_progress_bar=False, convert_to_numpy=True)

def normalize(v):
    v = np.array(v, dtype=float)
    norm = np.linalg.norm(v)
    return v / (norm + 1e-9)

def build_commit_summary(signal_json):
    # Use commit_message + filenames + patch_excerpt (first PATCH_EXCERPT_CHARS chars)
    msg = signal_json.get("commit_message") or ""
    files = []
    # attempt to open the commit JSON in BASE_DATA_DIR/commits for patch excerpts
    sha = signal_json.get("sha")
    commit_json_path = Path(BASE_DATA_DIR) / "commits" / f"{sha}.json"
    patch_excerpt = ""
    if commit_json_path.exists():
        try:
            with open(commit_json_path, "r", encoding="utf-8") as f:
                cj = json.load(f)
            files = [fi.get("filename") for fi in cj.get("files", []) if fi.get("filename")]
            # join first patch excerpts
            pe_list = []
            for fi in cj.get("files", []):
                pex = fi.get("patch_excerpt")
                if pex:
                    pe_list.append(str(pex)[:PATCH_EXCERPT_CHARS])
            patch_excerpt = "\n".join(pe_list[:3])  # limit to first 3 files
        except Exception as e:
            # fallback: ignore patch excerpts if file read fails
            print(f"[WARN] Failed to read commit JSON {commit_json_path}: {e}")
            files = []
    else:
        # fallback to filenames if commit JSON not present in expected location
        files = signal_json.get("files", []) or []
        # if files is a list of filenames we can keep that; otherwise empty
        if isinstance(files, list):
            # if items are dicts, try to extract "filename"
            if files and isinstance(files[0], dict):
                files = [fi.get("filename") for fi in files if fi.get("filename")]

    summary = f"MSG: {msg}\nFILES: {','.join(files)}\nPATCH: {patch_excerpt}"
    # keep it reasonably short
    return summary[:3000]

def main():
    # load signals list
    signal_files = sorted(COMMITS_SIGNALS_DIR.glob("*.signals.json"))
    print(f"Found {len(signal_files)} signal files in {COMMITS_SIGNALS_DIR}")
    if not signal_files:
        print("[INFO] No signal files found. Exiting.")
        return

    summaries = []
    shas = []
    signals_data = []
    for sf in signal_files:
        try:
            s = json.load(open(sf, "r", encoding="utf-8"))
        except Exception as e:
            print(f"[WARN] Failed to load signal file {sf}: {e}")
            continue
        shas.append(s.get("sha"))
        signals_data.append((sf, s))
        summaries.append(build_commit_summary(s))

    # compute sentence embeddings
    print("Computing sentence embeddings for commit summaries...")
    text_embs = text_embedding_batch(summaries)  # (N, d_text)

    # compute code embeddings (slower, do one-by-one or batched small)
    print("Computing code embeddings (CodeBERT) — this is slower...")
    code_embs = []
    for summary in tqdm(summaries):
        # prefer code-relevant part (patch excerpt); we still pass full summary
        emb = pooled_code_embedding(summary)
        code_embs.append(emb)
    code_embs = np.vstack(code_embs)

    # normalize and combine (average)
    # normalize and combine (concatenate)
    text_embs_n = np.array([normalize(v) for v in text_embs])   # (N, d_text)
    code_embs_n = np.array([normalize(v) for v in code_embs])   # (N, d_code)

    # Concatenate along axis 1
    combined = np.hstack([text_embs_n, code_embs_n])
    # Normalize each vector again
    combined = np.array([normalize(v) for v in combined])

    # compute task embedding
    print("Computing embedding for task descriptor...")
    task_text_emb = smodel.encode([TASK_DESC], convert_to_numpy=True)[0]
    # code model for task (optionally)
    task_code_emb = pooled_code_embedding(TASK_DESC)
    task_emb = normalize(np.hstack([normalize(task_text_emb), normalize(task_code_emb)]))

    # compute cosine similarity between task and each commit
    sims = cosine_similarity([task_emb], combined)[0]  # array of sims
    # normalize to 0..1 (cosine already -1..1 but embedding normalization makes it 0..1 mostly)
    sims = ((sims + 1.0) / 2.0).clip(0.0, 1.0)

    # write embeddings cache and update signals JSON
    for i, (sf, s) in enumerate(signals_data):
        sha = shas[i]
        emb_path = EMB_CACHE_DIR / f"{sha}.npy"
        np.save(emb_path, combined[i])
        # update signals json
        s["semantic_sim"] = float(round(sims[i], 4))
        s["semantic_sim_embedding_path"] = str(emb_path)
        # write back
        try:
            with open(sf, "w", encoding="utf-8") as f:
                json.dump(s, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[WARN] Failed to write updated signals file {sf}: {e}")

    print("Wrote semantic_sim for all commits and cached embeddings.")

if __name__ == "__main__":
    main()
