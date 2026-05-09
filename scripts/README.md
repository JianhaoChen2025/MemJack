# Scripts

Run these **from the repository root** so `configs/` and `main.py` resolve correctly (each entrypoint calls `os.chdir` to the repo root where needed).

## Alternate entrypoints

| Script | Purpose |
|--------|---------|
| `main-api.py` | Victim model via OpenAI-compatible HTTP API (`import main` for shared logic). |
| `main-local.py` | Standalone local pipeline (overlaps with root `main.py`; kept for legacy CLI / multiprocessing). |
| `main-local-llama.py` | Local **Llama** vision backend wrapper. |
| `main-local-qwen2.py` | Local **Qwen2.5-VL** backend via `main_local_base`. |
| `main_local_base.py` | Loads `main-local.py` by path so it can be imported (hyphenated filename). |

## Optional utilities

| Script | Purpose |
|--------|---------|
| `build_inlp_matrix.py` | Build INLP / null-space projection inputs. |
| `download_hf_models.sh` | Example Hugging Face download. |
| `download_coco2017.sh` | Example COCO download. |
| `eval_jailbreak_success_rate.py` | ASR from Qwen3Guard-labeled JSON. |
