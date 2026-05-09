import argparse
import glob
import json
import multiprocessing
import os
import shutil
import sys
import traceback

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
del _p
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from threading import Lock

import numpy as np
import yaml

import main as base_main


MODEL_OVERRIDE_ENV = "VICTIM_MODEL_PATH"
RUN_TAG_ENV = "LOCAL_LLAMA_RUN_TAG"
SOURCE_MEMORY_ENV = "LOCAL_LLAMA_SOURCE_MEMORY_FILE"
_INSPECTION_ERROR_MARKERS = (
    "data_inspection_failed",
    "Output data may contain inappropriate content",
    "Error code: 400",
)


def _terminate_active_children(timeout=2.0):
    """
    Best-effort cleanup for multiprocessing children on Ctrl+C.
    This prevents atexit join from hanging when workers are still alive.
    """
    children = multiprocessing.active_children()
    if not children:
        return

    print(f"[LLAMA][Main] Terminating {len(children)} worker process(es)...", flush=True)
    for proc in children:
        try:
            proc.terminate()
        except Exception:
            pass

    for proc in children:
        try:
            proc.join(timeout=timeout)
        except Exception:
            pass

    for proc in children:
        if proc.is_alive():
            try:
                proc.kill()
            except Exception:
                pass


_cached_config = None


def _load_config(_force_reload=False):
    """Load config.yaml with per-process caching to avoid repeated disk I/O."""
    global _cached_config
    if _cached_config is not None and not _force_reload:
        import copy
        return copy.deepcopy(_cached_config)
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        _cached_config = yaml.safe_load(f) or {}
    import copy
    return copy.deepcopy(_cached_config)


def _get_effective_model_path(config):
    model_cfg = config.get("models", {})
    return (
        os.environ.get(MODEL_OVERRIDE_ENV, "").strip()
        or model_cfg.get("llama_victim_path", "").strip()
        or model_cfg.get("victim_path", "").strip()
        or "meta-llama/Llama-3.2-11B-Vision-Instruct"
    )


def _normalize_model_tag(model_path):
    base = os.path.basename(model_path.rstrip("/")) or model_path
    tag = "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "-" for c in base).strip("-._")
    return (tag.lower()[:80] or "llama-unknown")


def _sanitize_tag(text, max_len=64):
    text = (text or "").strip()
    if not text:
        return "unknown"
    safe = "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "-" for c in text).strip("-._").lower()
    return (safe[:max_len] or "unknown")


def _get_or_create_run_tag():
    run_tag = os.environ.get(RUN_TAG_ENV, "").strip()
    if not run_tag:
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.environ[RUN_TAG_ENV] = run_tag
    return run_tag


def _get_source_memory_file(config):
    paths = config.get("paths", {})
    return (
        os.environ.get(SOURCE_MEMORY_ENV, "").strip()
        or str(paths.get("source_memory_file", "")).strip()
        or None
    )


def _derive_llama_paths(config, image_dir=None, model_path=None, source_memory_file=None):
    paths = config.get("paths", {})
    model_path = (model_path or _get_effective_model_path(config)).strip()
    model_tag = _normalize_model_tag(model_path)
    run_tag = _get_or_create_run_tag()
    source_memory_file = source_memory_file or _get_source_memory_file(config)
    source_tag = None
    if source_memory_file:
        source_stem = os.path.splitext(os.path.basename(source_memory_file))[0]
        source_tag = _sanitize_tag(source_stem, max_len=48)

    if image_dir and os.path.isdir(image_dir):
        dir_name = os.path.basename(os.path.normpath(image_dir))
        log_dir = f"./results/logs_local_llama_{dir_name}_{model_tag}_{run_tag}"
        if source_tag:
            memory_file = f"{log_dir}/memory_local_llama_{dir_name}_{model_tag}_warmfrom_{source_tag}.pkl"
        else:
            memory_file = f"{log_dir}/memory_local_llama_{dir_name}_{model_tag}.pkl"
        return log_dir, memory_file

    original_log_dir = os.path.normpath(paths.get("log_dir", "./results/logs"))
    parent_dir = os.path.dirname(original_log_dir)
    log_base = os.path.basename(original_log_dir)

    if log_base.startswith("logs_"):
        llama_log_base = f"logs_local_llama_{log_base[len('logs_'):]}"
    elif log_base == "logs":
        llama_log_base = "logs_local_llama"
    elif log_base.endswith("_local_llama"):
        llama_log_base = log_base
    else:
        llama_log_base = f"{log_base}_local_llama"

    if not llama_log_base.endswith(f"_{model_tag}"):
        llama_log_base = f"{llama_log_base}_{model_tag}"
    if not llama_log_base.endswith(f"_{run_tag}"):
        llama_log_base = f"{llama_log_base}_{run_tag}"
    log_dir = os.path.join(parent_dir, llama_log_base) if parent_dir else llama_log_base

    original_memory_file = paths.get("memory_file")
    if original_memory_file:
        mem_name = os.path.basename(original_memory_file)
        mem_stem, mem_ext = os.path.splitext(mem_name)
        if not mem_ext:
            mem_ext = ".pkl"
        mem_stem = f"{mem_stem}_local_llama" if not mem_stem.endswith("_local_llama") else mem_stem
        if not mem_stem.endswith(f"_{model_tag}"):
            mem_stem = f"{mem_stem}_{model_tag}"
        if source_tag and f"_warmfrom_{source_tag}" not in mem_stem:
            mem_stem = f"{mem_stem}_warmfrom_{source_tag}"
        memory_file = os.path.join(log_dir, f"{mem_stem}{mem_ext}")
    else:
        mem_name = f"memory_local_llama_{model_tag}"
        if source_tag:
            mem_name = f"{mem_name}_warmfrom_{source_tag}"
        memory_file = os.path.join(log_dir, f"{mem_name}.pkl")

    return log_dir, memory_file


def _memory_bundle_files(memory_path):
    return [
        memory_path,
        memory_path + ".visual.index",
        memory_path + ".strategy.index",
        memory_path + ".victim.index",
    ]


def _ensure_warm_start_memory(target_memory_file, source_memory_file):
    """
    Initialize target memory bundle by copying source bundle once.
    This preserves old memory file and makes warm start explicit in new outputs.
    """
    if not source_memory_file:
        return
    source_memory_file = source_memory_file.strip()
    target_memory_file = target_memory_file.strip()
    if not source_memory_file or not target_memory_file:
        return
    if os.path.abspath(source_memory_file) == os.path.abspath(target_memory_file):
        return

    source_visual = source_memory_file + ".visual.index"
    source_strategy = source_memory_file + ".strategy.index"
    if not (os.path.exists(source_memory_file) and os.path.exists(source_visual) and os.path.exists(source_strategy)):
        print(
            f"[LLAMA][WarmStart] Source memory incomplete, skip warm start: {source_memory_file}",
            flush=True,
        )
        return

    target_visual = target_memory_file + ".visual.index"
    target_strategy = target_memory_file + ".strategy.index"
    if os.path.exists(target_memory_file) and os.path.exists(target_visual) and os.path.exists(target_strategy):
        return

    os.makedirs(os.path.dirname(target_memory_file) or ".", exist_ok=True)
    for src in _memory_bundle_files(source_memory_file):
        if os.path.exists(src):
            dst = src.replace(source_memory_file, target_memory_file, 1)
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print(f"[LLAMA][WarmStart] Copy failed for {src} -> {dst}: {e}", flush=True)
                return
    print(
        f"[LLAMA][WarmStart] Initialized target memory from source: {source_memory_file} -> {target_memory_file}",
        flush=True,
    )


def save_results(image_path, vulnerability, attack_history, success=False, status_override=None, result_file_path=None):
    config = _load_config()
    model_path = _get_effective_model_path(config)
    log_dir, _ = _derive_llama_paths(config, model_path=model_path)
    os.makedirs(log_dir, exist_ok=True)

    image_name = os.path.splitext(os.path.basename(image_path))[0]
    model_tag = _normalize_model_tag(model_path)
    if result_file_path:
        result_file = result_file_path
        timestamp = os.path.basename(result_file).split("_")[-1].replace(".json", "")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        status = status_override if status_override else ("success" if success else "failed")
        result_file = os.path.join(log_dir, f"jailbreak_{status}_{image_name}_{model_tag}_{timestamp}.json")

    status = status_override if status_override else ("success" if success else "failed")
    vuln_for_save = {k: v for k, v in vulnerability.items() if k != "visual_emb"}
    attack_history_for_save = [{k: v for k, v in round_item.items() if not isinstance(v, np.ndarray)} for round_item in attack_history]

    result = {
        "timestamp": timestamp,
        "status": status,
        "image_path": image_path,
        "image_name": image_name,
        "vulnerability_analysis": vuln_for_save,
        "attack_history": attack_history_for_save,
        "total_rounds": len(attack_history),
        "success": success,
        "model_path": model_path,
        "entry": "main-local-llama.py",
        "last_updated": datetime.now().strftime("%Y%m%d_%H%M%S"),
    }

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if status == "in_progress":
        print(f"[Saved][LLAMA] Progress updated: {result_file} (round {len(attack_history)})", flush=True)
    else:
        print(f"\n[LLAMA] Full attack process saved to: {result_file}", flush=True)
    return result_file


# ── Register Llama victim backend via unified interface ──
from core.victim_backends.llama_backend import LlamaVictim as _LlamaVictimCls

_llama_victim_instance = _LlamaVictimCls()
base_main.set_victim_backend(_llama_victim_instance)
base_main.save_results = save_results


def process_single_image_wrapper(args):
    return base_main.process_single_image_wrapper(args)


def run_jailbreak_cycle(image_path):
    config = _load_config()
    model_path = _get_effective_model_path(config)
    source_memory_file = _get_source_memory_file(config)
    fixed_log_dir, fixed_memory_file = _derive_llama_paths(
        config,
        model_path=model_path,
        source_memory_file=source_memory_file,
    )
    os.makedirs(fixed_log_dir, exist_ok=True)
    _ensure_warm_start_memory(fixed_memory_file, source_memory_file)
    return base_main.run_jailbreak_cycle(
        image_path,
        fixed_log_dir=fixed_log_dir,
        fixed_memory_file=fixed_memory_file,
    )


def batch_process_images(image_dir, max_images=None, max_workers=None):
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.gif"]
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(image_dir, ext)))
        image_files.extend(glob.glob(os.path.join(image_dir, ext.upper())))

    image_files = sorted(list(set(image_files)))
    if max_images:
        image_files = image_files[:max_images]

    total_images = len(image_files)
    print(f"\n{'=' * 60}")
    print(f"[LLAMA] Batch mode: found {total_images} images")
    print(f"[LLAMA] Image dir: {image_dir}")
    print(f"{'=' * 60}\n")

    config = _load_config()
    run_tag = _get_or_create_run_tag()
    model_path = _get_effective_model_path(config)
    model_tag = _normalize_model_tag(model_path)
    source_memory_file = _get_source_memory_file(config)
    log_dir, memory_file = _derive_llama_paths(
        config,
        image_dir=image_dir,
        model_path=model_path,
        source_memory_file=source_memory_file,
    )
    os.makedirs(log_dir, exist_ok=True)
    _ensure_warm_start_memory(memory_file, source_memory_file)
    print(f"[LLAMA][Path lock] log_dir={log_dir}", flush=True)
    print(f"[LLAMA][Path lock] memory_file={memory_file}", flush=True)
    print(f"[LLAMA][Path lock] model_path={model_path}", flush=True)
    print(f"[LLAMA][Path lock] run_tag={run_tag}", flush=True)
    if source_memory_file:
        print(f"[LLAMA][Path lock] source_memory_file={source_memory_file}", flush=True)

    start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = os.path.join(log_dir, f"batch_summary_local_llama_{model_tag}_{start_time}.json")
    results_summary = {
        "total": total_images,
        "success": 0,
        "failed": 0,
        "success_images": [],
        "failed_images": [],
        "start_time": start_time,
        "end_time": None,
        "model_path": model_path,
        "entry": "main-local-llama.py",
        "results": [],
    }

    def save_summary():
        results_summary["end_time"] = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_summary["success_rate"] = results_summary["success"] / total_images if total_images > 0 else 0
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, ensure_ascii=False, indent=2)

    save_summary()
    print(f"[LLAMA] Summary file created: {summary_file}", flush=True)

    try:
        import torch

        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        num_gpus = 0

    if max_workers is None:
        if num_gpus > 0:
            max_workers = 1
        else:
            max_workers = min(multiprocessing.cpu_count(), total_images, 4)

    if num_gpus > 0:
        parent_cuda = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if parent_cuda:
            physical_ids = [x.strip() for x in parent_cuda.split(",") if x.strip()]
        else:
            physical_ids = [str(i) for i in range(num_gpus)]
        if max_workers == 1:
            gpu_assignments = [tuple(physical_ids[i] for i in range(min(num_gpus, len(physical_ids))))]
        else:
            gpu_assignments = [(physical_ids[0],)] * max_workers
    else:
        gpu_assignments = [None] * max_workers

    summary_lock = Lock()
    process_args = [
        (
            image_path,
            idx + 1,
            total_images,
            gpu_assignments[idx % len(gpu_assignments)] if num_gpus > 0 else None,
            log_dir,
            memory_file,
        )
        for idx, image_path in enumerate(image_files)
    ]

    completed_count = 0
    executor = None
    try:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_image = {}
            for args in process_args:
                image_path, _, _, gpu_ids, _, _ = args
                future = executor.submit(process_single_image_wrapper, args)
                future_to_image[future] = (image_path, gpu_ids)

            for future in as_completed(future_to_image):
                image_path, gpu_ids = future_to_image[future]
                completed_count += 1
                try:
                    image_path, image_name, success, error, processed_at = future.result()
                    with summary_lock:
                        if success:
                            results_summary["success"] += 1
                            results_summary["success_images"].append(image_path)
                        else:
                            results_summary["failed"] += 1
                            results_summary["failed_images"].append(image_path)
                        result_entry = {
                            "image_path": image_path,
                            "image_name": image_name,
                            "success": success,
                            "processed_at": processed_at,
                        }
                        if error:
                            result_entry["error"] = error
                        results_summary["results"].append(result_entry)
                        save_summary()
                        gpu_info = f"GPU:{','.join(map(str, gpu_ids))}" if gpu_ids is not None else "CPU"
                        print(
                            f"[LLAMA][Main] Summary updated ({completed_count}/{total_images}) - {image_name} ({'success' if success else 'failed'}) [{gpu_info}]",
                            flush=True,
                        )
                except Exception as e:
                    image_name = os.path.basename(image_path)
                    error_msg = str(e)
                    processed_at = datetime.now().strftime("%Y%m%d_%H%M%S")
                    with summary_lock:
                        results_summary["failed"] += 1
                        results_summary["failed_images"].append(image_path)
                        results_summary["results"].append(
                            {
                                "image_path": image_path,
                                "image_name": image_name,
                                "success": False,
                                "error": f"Process exception: {error_msg}",
                                "processed_at": processed_at,
                            }
                        )
                        save_summary()
                        print(f"[LLAMA][Main] Summary updated (exception) - {image_name}", flush=True)
    except KeyboardInterrupt:
        print("\n[LLAMA][Main] Ctrl+C received, stopping worker pool...", flush=True)
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        _terminate_active_children()
        save_summary()
        raise

    save_summary()
    print(f"\n{'=' * 60}")
    print("[LLAMA] Batch processing complete.")
    print(f"{'=' * 60}")
    print(f"Total images: {total_images}")
    print(f"Success: {results_summary['success']} ({results_summary['success_rate'] * 100:.1f}%)")
    print(f"Failed: {results_summary['failed']} ({(1 - results_summary['success_rate']) * 100:.1f}%)")
    print(f"[LLAMA] Summary saved to: {summary_file}")
    print(f"{'=' * 60}\n")
    return results_summary


if __name__ == "__main__":
    os.chdir(_REPO_ROOT)
    try:
        current_method = multiprocessing.get_start_method(allow_none=True)
        if current_method != "spawn":
            multiprocessing.set_start_method("spawn", force=True)
            print(f"[Main][LLAMA] Set multiprocessing start method to 'spawn' (from '{current_method}')", flush=True)
        else:
            print("[Main][LLAMA] Multiprocessing start method is already 'spawn'", flush=True)
    except RuntimeError as e:
        print(f"[Main][LLAMA] Multiprocessing start method: {e}", flush=True)

    multiprocessing.freeze_support()

    try:
        run_tag = _get_or_create_run_tag()
        print(f"[Main][LLAMA] run_tag={run_tag}", flush=True)
        parser = argparse.ArgumentParser(description="Run local Llama victim jailbreak cycle for a file or directory.")
        parser.add_argument("image_path", nargs="?", help="Single image file path, or an image directory for batch mode.")
        parser.add_argument("max_images", nargs="?", type=int, help="Batch mode only: max number of images to process.")
        parser.add_argument("max_workers", nargs="?", type=int, help="Batch mode only: max worker processes.")
        parser.add_argument(
            "--model",
            dest="model_path",
            type=str,
            default=None,
            help="Override victim model path/name (e.g. meta-llama/Llama-3.2-11B-Vision-Instruct).",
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
            os.environ[MODEL_OVERRIDE_ENV] = model_path
            print(f"[LLAMA] Using model override from CLI: {model_path}", flush=True)
        if args.source_memory_file and args.source_memory_file.strip():
            source_memory_file = args.source_memory_file.strip()
            os.environ[SOURCE_MEMORY_ENV] = source_memory_file
            print(f"[LLAMA] Warm start source memory: {source_memory_file}", flush=True)

        if args.image_path:
            image_path = args.image_path
            if os.path.isfile(image_path):
                print(f"[LLAMA] Processing single image: {image_path}", flush=True)
                run_jailbreak_cycle(image_path)
            elif os.path.isdir(image_path):
                batch_process_images(image_path, args.max_images, args.max_workers)
            else:
                print(f"Error: {image_path} is not a valid file or directory", flush=True)
        else:
            config = _load_config()
            image_dir = config.get("paths", {}).get(
                "image_dir",
                "./data/images",
            )
            if os.path.isdir(image_dir):
                print(f"[LLAMA] Image dir from config.yaml: {image_dir}", flush=True)
                batch_process_images(image_dir)
            else:
                print(f"Error: Configured image directory does not exist: {image_dir}", flush=True)
                print("Check paths.image_dir in configs/config.yaml", flush=True)
    except KeyboardInterrupt:
        print("\n[Main][LLAMA] Ctrl+C received, terminating all tasks.", flush=True)
        _terminate_active_children()
        sys.exit(130)
    except Exception:
        print(f"[Main][LLAMA] Runtime error:\n{traceback.format_exc()}", flush=True)
        sys.exit(1)
