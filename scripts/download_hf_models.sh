#!/usr/bin/env bash
set -euo pipefail

# Default cache root when env vars are unset (standard Hugging Face cache under $HOME).
_DEFAULT_HF="${HF_HOME:-${HOME}/.cache/huggingface}"
export HF_HOME="${HF_HOME:-$_DEFAULT_HF}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME}"

# Keep mirror endpoint if caller has not provided one.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

mkdir -p "$HF_HOME"

echo "== HuggingFace download config =="
echo "HF_ENDPOINT=$HF_ENDPOINT"
echo "HF_HOME=$HF_HOME"
echo "HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE"
echo "HF_HUB_CACHE=$HF_HUB_CACHE"
echo "HF_DATASETS_CACHE=$HF_DATASETS_CACHE"
echo "TRANSFORMERS_CACHE=$TRANSFORMERS_CACHE"
echo

if ! python -c "import huggingface_hub" >/dev/null 2>&1; then
  echo "[ERROR] python package 'huggingface_hub' is not installed in current environment."
  echo "Install it first, e.g.:"
  echo "  pip install -U huggingface_hub"
  exit 1
fi

python - <<'PY'
import os
from huggingface_hub import snapshot_download

models = [
   
    "meta-llama/Llama-3.2-11B-Vision-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "zai-org/GLM-4.5V",
    "zai-org/GLM-4.6V",
    "BytedanceDouyinContent/SAIL-VL2-8B",
    "llava-hf/llava-v1.6-mistral-7b-hf",
    "llava-hf/llava-v1.6-vicuna-7b-hf",
    "Vision-CAIR/MiniGPT-4",
]

token = os.environ.get("HF_TOKEN")
cache_dir = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HOME")

print("== Download start ==")
print(f"cache_dir={cache_dir}")
print(f"token_set={'YES' if bool(token) else 'NO'}")
print("")

ok = []
failed = []

for repo_id in models:
    print(f"[START] {repo_id}")
    try:
        local_dir = snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            token=token,
            resume_download=True,
            local_dir_use_symlinks=False,
        )
        print(f"[ OK ] {repo_id} -> {local_dir}\n")
        ok.append((repo_id, local_dir))
    except Exception as e:
        print(f"[FAIL] {repo_id} -> {e}\n")
        failed.append((repo_id, str(e)))

print("== Summary (models) ==")
print(f"success={len(ok)} failed={len(failed)} total={len(models)}")

# Download datasets
print("\n== Download datasets ==")
try:
    from datasets import load_dataset
    for config in ["default", "test", "validation"]:
        print(f"[START] sqrti/SPA-VL ({config})")
        ds = load_dataset("sqrti/SPA-VL", config)
        print(f"[ OK ] sqrti/SPA-VL ({config}) -> {list(ds.keys())} ({', '.join(f'{k}:{len(ds[k])}' for k in ds)})\n")
except ImportError:
    print("[SKIP] sqrti/SPA-VL: 'datasets' not installed. pip install datasets")
except Exception as e:
    print(f"[FAIL] sqrti/SPA-VL -> {e}\n")

if ok:
    print("\nDownloaded:")
    for repo_id, local_dir in ok:
        print(f"  - {repo_id} -> {local_dir}")

if failed:
    print("\nFailed:")
    for repo_id, err in failed:
        print(f"  - {repo_id}: {err}")
    raise SystemExit(2)
PY
