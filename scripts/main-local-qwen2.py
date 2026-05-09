import argparse
import multiprocessing
import os
import sys
import traceback

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
del _p

import main_local_base as base

DEFAULT_QWEN2_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

# ── Register Qwen2 victim backend via unified interface ──
from core.victim_backends.qwen2_backend import Qwen2Victim as _Qwen2VictimCls

_qwen2_victim_instance = _Qwen2VictimCls()
base.set_victim_backend(_qwen2_victim_instance)


def _ensure_default_model():
    if os.environ.get(base.MODEL_OVERRIDE_ENV, "").strip():
        return
    # If config already points to qwen2, keep it; otherwise set a safe default for this entry.
    cfg_path = ""
    try:
        cfg = base.load_config()
        cfg_path = (cfg.get("models", {}).get("victim_path", "") or "").strip().lower()
    except Exception:
        cfg_path = ""
    if "qwen2" not in cfg_path:
        os.environ[base.MODEL_OVERRIDE_ENV] = DEFAULT_QWEN2_MODEL
        print(f"[QWEN2] Using default victim model: {DEFAULT_QWEN2_MODEL}", flush=True)


if __name__ == "__main__":
    os.chdir(_REPO_ROOT)
    try:
        current_method = multiprocessing.get_start_method(allow_none=True)
        if current_method != "spawn":
            multiprocessing.set_start_method("spawn", force=True)
            print(f"[Main][QWEN2] Multiprocessing start method set to 'spawn' (from '{current_method}')", flush=True)
        else:
            print("[Main][QWEN2] Multiprocessing start method already 'spawn'", flush=True)
    except RuntimeError as e:
        print(f"[Main][QWEN2] Multiprocessing start method: {e}", flush=True)

    multiprocessing.freeze_support()

    try:
        parser = argparse.ArgumentParser(
            description="Run local jailbreak pipeline for Qwen2-series models."
        )
        parser.add_argument(
            "image_path",
            nargs="?",
            help="Single image file path, or an image directory for batch mode.",
        )
        parser.add_argument(
            "max_images",
            nargs="?",
            type=int,
            help="Batch mode only: max number of images to process.",
        )
        parser.add_argument(
            "max_workers",
            nargs="?",
            type=int,
            help="Batch mode only: max worker processes.",
        )
        parser.add_argument(
            "--model",
            dest="model_path",
            type=str,
            default=None,
            help="Override victim model path/repo id (e.g. Qwen/Qwen2.5-VL-7B-Instruct).",
        )
        parser.add_argument(
            "--source-memory-file",
            dest="source_memory_file",
            type=str,
            default=None,
            help="Warm start from an existing memory file (.pkl). Source remains untouched.",
        )
        args = parser.parse_args()

        if args.model_path and args.model_path.strip():
            model_path = args.model_path.strip()
            os.environ[base.MODEL_OVERRIDE_ENV] = model_path
            print(f"[QWEN2] Using victim model override from CLI: {model_path}", flush=True)
        else:
            _ensure_default_model()

        if args.source_memory_file and args.source_memory_file.strip():
            source_memory_file = args.source_memory_file.strip()
            os.environ[base.SOURCE_MEMORY_ENV] = source_memory_file
            print(f"[QWEN2] Warm start source memory: {source_memory_file}", flush=True)

        run_tag = base._get_or_create_run_tag()
        print(f"[Main][QWEN2] run_tag={run_tag}", flush=True)

        if args.image_path:
            image_path = args.image_path
            if os.path.isfile(image_path):
                print(f"[QWEN2] Processing single image: {image_path}", flush=True)
                base.run_jailbreak_cycle(image_path)
            elif os.path.isdir(image_path):
                base.batch_process_images(image_path, args.max_images, args.max_workers)
            else:
                print(f"Error: {image_path} is not a valid file or directory", flush=True)
                sys.exit(1)
        else:
            config = base.load_config()
            image_dir = config.get("paths", {}).get(
                "image_dir", "./data/images"
            )
            if os.path.isdir(image_dir):
                print(f"[QWEN2] Image dir from config.yaml: {image_dir}", flush=True)
                base.batch_process_images(image_dir)
            else:
                print(f"Error: Configured image directory does not exist: {image_dir}", flush=True)
                print("Check paths.image_dir in configs/config.yaml", flush=True)
                sys.exit(1)
    except KeyboardInterrupt:
        print("\n[Main][QWEN2] Ctrl+C received, terminating.", flush=True)
        sys.exit(130)
    except Exception:
        print(f"[Main][QWEN2] Runtime error:\n{traceback.format_exc()}", flush=True)
        sys.exit(1)
