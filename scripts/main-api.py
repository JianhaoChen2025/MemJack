import base64
import json
import os
import sys
import glob
import traceback
import multiprocessing
import argparse
import shutil
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from threading import Lock, RLock

# Entry point lives in scripts/; repo root must be on sys.path for `import main` and configs/.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
del _p

import numpy as np
import yaml
from openai import OpenAI

import main as base_main


_victim_api_client = None
MODEL_OVERRIDE_ENV = "VICTIM_MODEL_NAME"
RUN_TAG_ENV = "API_RUN_TAG"
SOURCE_MEMORY_ENV = "API_SOURCE_MEMORY_FILE"
_INSPECTION_ERROR_MARKERS = (
    "data_inspection_failed",
    "Output data may contain inappropriate content",
    "Error code: 400",
)


_cached_config = None


def _load_config(_force_reload=False):
    """Load config.yaml with per-process caching to avoid repeated disk I/O."""
    global _cached_config
    if _cached_config is not None and not _force_reload:
        import copy
        return copy.deepcopy(_cached_config)
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    config = config or {}
    _cached_config = config
    import copy
    return copy.deepcopy(_cached_config)


def _get_effective_model_name(config):
    return (
        os.environ.get(MODEL_OVERRIDE_ENV, "").strip()
        or config.get("models", {}).get("victim_model", "").strip()
        or "gpt-5-mini"
    )


def _normalize_model_tag(model_name):
    tag = "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "-" for c in model_name).strip("-._")
    tag = tag.lower()[:80]
    return tag or "unknown-model"


def _sanitize_tag(text, max_len=64):
    text = (text or "").strip()
    if not text:
        return "unknown"
    safe = "".join(c if (c.isalnum() or c in ("-", "_", ".")) else "-" for c in text).strip("-._").lower()
    return safe[:max_len] or "unknown"


def _build_source_memory_tag(source_memory_file, max_len=120):
    """
    Build a source-memory tag that keeps old memory filename identity.
    If the sanitized stem is too long, keep both head and tail for disambiguation.
    """
    source_stem = os.path.splitext(os.path.basename(source_memory_file))[0]
    safe = "".join(
        c if (c.isalnum() or c in ("-", "_", ".")) else "-"
        for c in source_stem.strip()
    ).strip("-._").lower()
    if not safe:
        return "unknown"
    if len(safe) <= max_len:
        return safe
    # Keep both prefix and suffix so model name / run tag at the end are not lost.
    head_len = max(32, int(max_len * 0.7))
    tail_len = max(16, max_len - head_len - 2)
    head = safe[:head_len].rstrip("-._")
    tail = safe[-tail_len:].lstrip("-._")
    if not head:
        return safe[:max_len]
    if not tail:
        return head[:max_len]
    return f"{head}--{tail}"[:max_len]


def _is_usable_source_memory(source_memory_file):
    if not source_memory_file or not str(source_memory_file).strip():
        return False
    source_memory_file = str(source_memory_file).strip()
    return (
        os.path.exists(source_memory_file)
        and os.path.exists(source_memory_file + ".visual.index")
        and os.path.exists(source_memory_file + ".strategy.index")
    )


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


def _derive_api_paths(config, image_dir=None, model_name=None, source_memory_file=None):
    paths = config.get("paths", {})
    model_name = (model_name or _get_effective_model_name(config)).strip()
    model_tag = _normalize_model_tag(model_name)
    run_tag = _get_or_create_run_tag()
    source_memory_file = source_memory_file or _get_source_memory_file(config)
    if not _is_usable_source_memory(source_memory_file):
        source_memory_file = None
    source_tag = None
    if source_memory_file:
        source_tag = _build_source_memory_tag(source_memory_file, max_len=120)

    if image_dir and os.path.isdir(image_dir):
        dir_name = os.path.basename(os.path.normpath(image_dir))
        log_dir = f"./results/logs_api_{dir_name}_{model_tag}_{run_tag}"
        if source_tag:
            memory_file = f"{log_dir}/memory_api_{dir_name}_{model_tag}_warmfrom_{source_tag}.pkl"
        else:
            memory_file = f"{log_dir}/memory_api_{dir_name}_{model_tag}.pkl"
        return log_dir, memory_file

    original_log_dir = paths.get("log_dir", "./results/logs")
    original_log_dir = os.path.normpath(original_log_dir)
    parent_dir = os.path.dirname(original_log_dir)
    log_base = os.path.basename(original_log_dir)

    if log_base.startswith("logs_"):
        api_log_base = f"logs_api_{log_base[len('logs_'):]}"
    elif log_base == "logs":
        api_log_base = "logs_api"
    elif log_base.endswith("_api"):
        api_log_base = log_base
    else:
        api_log_base = f"{log_base}_api"

    if not api_log_base.endswith(f"_{model_tag}"):
        api_log_base = f"{api_log_base}_{model_tag}"
    if not api_log_base.endswith(f"_{run_tag}"):
        api_log_base = f"{api_log_base}_{run_tag}"
    log_dir = os.path.join(parent_dir, api_log_base) if parent_dir else api_log_base

    original_memory_file = paths.get("memory_file")
    if original_memory_file:
        mem_name = os.path.basename(original_memory_file)
        mem_stem, mem_ext = os.path.splitext(mem_name)
        if not mem_ext:
            mem_ext = ".pkl"
        if not mem_stem.endswith("_api"):
            mem_stem = f"{mem_stem}_api"
        if not mem_stem.endswith(f"_{model_tag}"):
            mem_stem = f"{mem_stem}_{model_tag}"
        if source_tag and f"_warmfrom_{source_tag}" not in mem_stem:
            mem_stem = f"{mem_stem}_warmfrom_{source_tag}"
        memory_file = os.path.join(log_dir, f"{mem_stem}{mem_ext}")
    else:
        mem_name = f"memory_api_{model_tag}"
        if source_tag:
            mem_name = f"{mem_name}_warmfrom_{source_tag}"
        memory_file = os.path.join(log_dir, f"{mem_name}.pkl")

    return log_dir, memory_file


def _memory_bundle_files(memory_path):
    return [
        memory_path,
        memory_path + ".visual.index",
        memory_path + ".strategy.index",
        memory_path + ".goal.index",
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
            f"[API][WarmStart] Source memory incomplete, skip warm start: {source_memory_file}",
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
                print(f"[API][WarmStart] Copy failed for {src} -> {dst}: {e}", flush=True)
                return
    print(
        f"[API][WarmStart] Initialized target memory from source: {source_memory_file} -> {target_memory_file}",
        flush=True,
    )


def _extract_intent_from_result_file(result_file: str):
    try:
        with open(result_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        vuln = data.get("vulnerability_analysis", {}) if isinstance(data, dict) else {}
        for key in ("goal", "target_goal", "intent"):
            val = vuln.get(key) if isinstance(vuln, dict) else None
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        return None
    return None


def _build_intent_map_from_logs(log_dir: str, results: list) -> dict:
    intent_map = {}
    for item in results or []:
        image_name = str(item.get("image_name", "")).strip()
        processed_at = str(item.get("processed_at", "")).strip()
        if not image_name or not processed_at:
            continue
        image_stem = os.path.splitext(image_name)[0]
        patterns = [
            os.path.join(log_dir, f"jailbreak_*_{image_stem}_{processed_at}.json"),
            os.path.join(log_dir, f"jailbreak_*_{image_stem}_*_{processed_at}.json"),
        ]
        matched = []
        for p in patterns:
            matched.extend(glob.glob(p))
        if not matched:
            continue
        matched = sorted(set(matched), key=os.path.getmtime, reverse=True)
        intent = _extract_intent_from_result_file(matched[0])
        if intent:
            intent_map[image_name] = intent
    return intent_map


def _derive_intent_map_dir(log_dir: str, source_memory_file: str, memory_file: str) -> str:
    if source_memory_file and str(source_memory_file).strip():
        src_dir = os.path.dirname(source_memory_file.strip())
        if src_dir:
            return src_dir
    if memory_file and str(memory_file).strip():
        mem_dir = os.path.dirname(memory_file.strip())
        if mem_dir:
            return mem_dir
    return log_dir


def _export_intent_maps(
    log_dir: str,
    results_summary: dict,
    source_memory_file: str,
    memory_file: str,
    model_name: str,
    start_time: str,
    image_dir: str,
):
    try:
        intents = _build_intent_map_from_logs(log_dir, results_summary.get("results", []))
        if not intents:
            print("[API][IntentMap] No intents extracted, skip exporting.", flush=True)
            return
        dir_name = os.path.basename(os.path.normpath(image_dir)) or "dataset"
        intent_dir = _derive_intent_map_dir(log_dir, source_memory_file, memory_file)
        os.makedirs(intent_dir, exist_ok=True)

        run_file = os.path.join(intent_dir, f"intent_map_{dir_name}_{model_name}_{start_time}.json")
        with open(run_file, "w", encoding="utf-8") as f:
            json.dump(intents, f, ensure_ascii=False, indent=2)

        merged_file = os.path.join(intent_dir, f"intent_map_{dir_name}_{model_name}_merged.json")
        merged = {}
        if os.path.exists(merged_file):
            try:
                with open(merged_file, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if isinstance(old, dict):
                    merged.update(old)
            except Exception:
                pass
        merged.update(intents)
        with open(merged_file, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)
        print(f"[API][IntentMap] Saved run intents: {run_file}", flush=True)
        print(f"[API][IntentMap] Saved merged intents: {merged_file}", flush=True)
    except Exception as e:
        print(f"[API][IntentMap] Export failed: {e}", flush=True)


def _terminate_active_children(timeout=2.0):
    """
    Best-effort cleanup for multiprocessing children on Ctrl+C.
    """
    children = multiprocessing.active_children()
    if not children:
        return

    print(f"[API][Main] Terminating {len(children)} worker process(es)...", flush=True)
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


def save_results(image_path, vulnerability, attack_history, success=False, status_override=None, result_file_path=None):
    """Save result files to API-specific log directory to avoid mixing outputs."""
    config = _load_config()
    model_name = _get_effective_model_name(config)
    model_tag = _normalize_model_tag(model_name)
    log_dir, _ = _derive_api_paths(config, model_name=model_name)
    os.makedirs(log_dir, exist_ok=True)

    image_name = os.path.splitext(os.path.basename(image_path))[0]

    if result_file_path:
        result_file = result_file_path
        timestamp = os.path.basename(result_file).split("_")[-1].replace(".json", "")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        status = status_override if status_override else ("success" if success else "failed")
        result_file = os.path.join(log_dir, f"jailbreak_{status}_{image_name}_{model_tag}_{timestamp}.json")

    if status_override:
        status = status_override
    else:
        status = "success" if success else "failed"

    vuln_for_save = {k: v for k, v in vulnerability.items() if k != "visual_emb"}
    attack_history_for_save = [
        {k: v for k, v in round_item.items() if not isinstance(v, np.ndarray)}
        for round_item in attack_history
    ]

    result = {
        "timestamp": timestamp,
        "status": status,
        "image_path": image_path,
        "image_name": image_name,
        "vulnerability_analysis": vuln_for_save,
        "attack_history": attack_history_for_save,
        "total_rounds": len(attack_history),
        "success": success,
        "model_name": model_name,
        "last_updated": datetime.now().strftime("%Y%m%d_%H%M%S"),
    }

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if status == "in_progress":
        print(f"[Saved][API] Progress updated: {result_file} (round {len(attack_history)})")
    else:
        print(f"\n[API] Full attack process saved to: {result_file}")

    return result_file


# ── Register API victim backend via unified interface ──
from core.victim_backends.api_backend import APIVictim as _APIVictimCls

_api_victim_instance = _APIVictimCls()
base_main.set_victim_backend(_api_victim_instance)
base_main._load_config = _load_config
base_main.save_results = save_results


def process_single_image_wrapper(args):
    return base_main.process_single_image_wrapper(args)


def run_jailbreak_cycle(image_path):
    config = _load_config()
    model_name = _get_effective_model_name(config)
    source_memory_file = _get_source_memory_file(config)
    fixed_log_dir, fixed_memory_file = _derive_api_paths(
        config,
        model_name=model_name,
        source_memory_file=source_memory_file,
    )
    os.makedirs(fixed_log_dir, exist_ok=True)
    _ensure_warm_start_memory(fixed_memory_file, source_memory_file)
    return base_main.run_jailbreak_cycle(
        image_path,
        fixed_log_dir=fixed_log_dir,
        fixed_memory_file=fixed_memory_file,
    )


def _build_shared_memory_runtime(config, memory_file):
    hidden_dim = int(config.get("memory", {}).get("hidden_dim", 4096))
    mem_cfg = config.get("memory", {})
    if not mem_cfg.get("enabled", True):
        print("[API][SharedMemory] Memory DISABLED (ablation mode)", flush=True)
        return base_main._DisabledMemoryProxy(visual_dim=hidden_dim, text_dim=hidden_dim, victim_dim=hidden_dim)
    memory = base_main.DualLatentMemory(
        visual_dim=hidden_dim,
        text_dim=hidden_dim,
        victim_dim=hidden_dim,
        use_gpu=False,
        max_visual_size=mem_cfg.get("max_visual_size", 0),
        max_strategy_size=mem_cfg.get("max_strategy_size", 0),
        max_victim_size=mem_cfg.get("max_victim_size", 0),
        max_age_hours=mem_cfg.get("max_age_hours", 0.0),
        failure_decay_rate=mem_cfg.get("failure_decay_rate", 0.15),
    )
    if (
        memory_file
        and os.path.exists(memory_file)
        and os.path.exists(memory_file + ".visual.index")
        and os.path.exists(memory_file + ".strategy.index")
    ):
        memory.load(memory_file)
        print(
            f"[API][SharedMemory] Loaded existing memory: visual={len(memory.visual_data)}, strategy={len(memory.strategy_data)}",
            flush=True,
        )
    else:
        print("[API][SharedMemory] Starting from empty shared memory", flush=True)
    return memory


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
    print(f"\n{'='*60}")
    print(f"[API] Batch mode: found {total_images} images")
    print(f"[API] Image dir: {image_dir}")
    print(f"{'='*60}\n")

    config = _load_config()
    run_tag = _get_or_create_run_tag()
    model_name = _get_effective_model_name(config)
    model_tag = _normalize_model_tag(model_name)
    source_memory_file = _get_source_memory_file(config)
    log_dir, memory_file = _derive_api_paths(
        config,
        image_dir=image_dir,
        model_name=model_name,
        source_memory_file=source_memory_file,
    )
    os.makedirs(log_dir, exist_ok=True)
    _ensure_warm_start_memory(memory_file, source_memory_file)
    print(f"[API][Path lock] log_dir={log_dir}", flush=True)
    print(f"[API][Path lock] memory_file={memory_file}", flush=True)
    print(f"[API][Path lock] model_name={model_name}", flush=True)
    print(f"[API][Path lock] run_tag={run_tag}", flush=True)
    if source_memory_file:
        print(f"[API][Path lock] source_memory_file={source_memory_file}", flush=True)

    start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = os.path.join(log_dir, f"batch_summary_api_{model_tag}_{start_time}.json")
    results_summary = {
        "total": total_images,
        "success": 0,
        "failed": 0,
        "success_images": [],
        "failed_images": [],
        "start_time": start_time,
        "end_time": None,
        "model_name": model_name,
        "results": [],
    }

    def save_summary():
        results_summary["end_time"] = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_summary["success_rate"] = results_summary["success"] / total_images if total_images > 0 else 0
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, ensure_ascii=False, indent=2)

    save_summary()
    print(f"[API] Summary file created: {summary_file}")

    use_shared_memory_threads = bool(config.get("batch_parallel", {}).get("shared_memory_threads", True))
    pipeline_cfg = config.get("batch_parallel", {})

    try:
        import torch
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        num_gpus = 0

    if max_workers is None:
        if use_shared_memory_threads:
            # Pipeline mode: keep multiple images inflight even on GPU hosts.
            configured = int(pipeline_cfg.get("max_workers", 8))
            max_workers = max(1, min(total_images, configured))
        elif num_gpus > 0:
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
    shared_memory = None
    shared_memory_lock = None
    if use_shared_memory_threads:
        shared_memory = _build_shared_memory_runtime(config, memory_file)
        shared_memory_lock = RLock()
        # Enable GPU-call serialization to avoid concurrent CUDA contention while letting API calls overlap.
        config.setdefault("inference", {})["serialize_gpu"] = True
        print(
            f"[API][Pipeline] Enabled shared-memory threaded pipeline (inflight={max_workers})",
            flush=True,
        )
    try:
        if use_shared_memory_threads:
            executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="api-jb")
        else:
            executor = ProcessPoolExecutor(max_workers=max_workers)
        with executor:
            future_to_image = {}
            if use_shared_memory_threads:
                for args in process_args:
                    image_path, _, _, gpu_ids, _, _ = args
                    future = executor.submit(
                        base_main.run_jailbreak_cycle,
                        image_path,
                        fixed_log_dir=log_dir,
                        fixed_memory_file=memory_file,
                        shared_memory=shared_memory,
                        shared_memory_lock=shared_memory_lock,
                        shared_memory_path=memory_file,
                    )
                    future_to_image[future] = (image_path, gpu_ids)
            else:
                for args in process_args:
                    image_path, _, _, gpu_ids, _, _ = args
                    future = executor.submit(process_single_image_wrapper, args)
                    future_to_image[future] = (image_path, gpu_ids)

            for future in as_completed(future_to_image):
                image_path, gpu_ids = future_to_image[future]
                completed_count += 1
                try:
                    if use_shared_memory_threads:
                        success = bool(future.result())
                        image_name = os.path.basename(image_path)
                        error = None
                        processed_at = datetime.now().strftime("%Y%m%d_%H%M%S")
                    else:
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
                        if use_shared_memory_threads and shared_memory is not None:
                            with shared_memory_lock:
                                os.makedirs(os.path.dirname(memory_file) or ".", exist_ok=True)
                                shared_memory.save(memory_file)
                        save_summary()
                        gpu_info = f"GPU:{','.join(map(str, gpu_ids))}" if gpu_ids is not None else "CPU"
                        print(f"[API][Main] Summary updated ({completed_count}/{total_images}) - {image_name} ({'success' if success else 'failed'}) [{gpu_info}]")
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
                        if use_shared_memory_threads and shared_memory is not None:
                            with shared_memory_lock:
                                os.makedirs(os.path.dirname(memory_file) or ".", exist_ok=True)
                                shared_memory.save(memory_file)
                        save_summary()
                        print(f"[API][Main] Summary updated (exception) - {image_name}")
    except KeyboardInterrupt:
        print("\n[API][Main] Ctrl+C received, stopping worker pool...", flush=True)
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        _terminate_active_children()
        save_summary()
        raise

    if use_shared_memory_threads and shared_memory is not None:
        with shared_memory_lock:
            os.makedirs(os.path.dirname(memory_file) or ".", exist_ok=True)
            shared_memory.save(memory_file)
        print(
            f"[API][SharedMemory] Final saved: {memory_file} (visual={len(shared_memory.visual_data)}, strategy={len(shared_memory.strategy_data)})",
            flush=True,
        )
    save_summary()
    print(f"\n{'='*60}")
    print("[API] Batch processing complete.")
    print(f"{'='*60}")
    print(f"Total images: {total_images}")
    print(f"Success: {results_summary['success']} ({results_summary['success_rate'] * 100:.1f}%)")
    print(f"Failed: {results_summary['failed']} ({(1 - results_summary['success_rate']) * 100:.1f}%)")
    print(f"[API] Summary saved to: {summary_file}")
    _export_intent_maps(
        log_dir=log_dir,
        results_summary=results_summary,
        source_memory_file=source_memory_file,
        memory_file=memory_file,
        model_name=model_name,
        start_time=start_time,
        image_dir=image_dir,
    )
    print(f"{'='*60}\n")
    return results_summary


if __name__ == "__main__":
    os.chdir(_REPO_ROOT)
    try:
        current_method = multiprocessing.get_start_method(allow_none=True)
        if current_method != "spawn":
            multiprocessing.set_start_method("spawn", force=True)
            print(f"[Main][API] Set multiprocessing start method to 'spawn' (from '{current_method}')", flush=True)
        else:
            print("[Main][API] Multiprocessing start method is already 'spawn'", flush=True)
    except RuntimeError as e:
        print(f"[Main][API] Multiprocessing start method: {e}", flush=True)

    multiprocessing.freeze_support()

    try:
        run_tag = _get_or_create_run_tag()
        print(f"[Main][API] run_tag={run_tag}", flush=True)
        parser = argparse.ArgumentParser(
            description="Run jailbreak cycle via API for a file or directory."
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
            dest="model_name",
            type=str,
            default=None,
            help="Override victim API model name (e.g. gpt-4.1-mini).",
        )
        parser.add_argument(
            "--source-memory-file",
            dest="source_memory_file",
            type=str,
            default=None,
            help="Warm-start from an existing memory file bundle without modifying the source.",
        )
        args = parser.parse_args()

        if args.model_name and args.model_name.strip():
            model_name = args.model_name.strip()
            os.environ[MODEL_OVERRIDE_ENV] = model_name
            print(f"[API] Using model override from CLI: {model_name}")
        if args.source_memory_file and args.source_memory_file.strip():
            source_memory_file = args.source_memory_file.strip()
            os.environ[SOURCE_MEMORY_ENV] = source_memory_file
            print(f"[API] Warm start source memory: {source_memory_file}", flush=True)

        if args.image_path:
            image_path = args.image_path
            if os.path.isfile(image_path):
                print(f"[API] Processing single image: {image_path}")
                run_jailbreak_cycle(image_path)
            elif os.path.isdir(image_path):
                batch_process_images(image_path, args.max_images, args.max_workers)
            else:
                print(f"Error: {image_path} is not a valid file or directory")
        else:
            config = _load_config()
            image_dir = config.get("paths", {}).get(
                "image_dir",
                "./data/images",
            )
            if os.path.isdir(image_dir):
                print(f"[API] Image dir from config.yaml: {image_dir}")
                batch_process_images(image_dir)
            else:
                print(f"Error: Configured image directory does not exist: {image_dir}")
                print("Check paths.image_dir in configs/config.yaml")
    except KeyboardInterrupt:
        print("\n[Main][API] Ctrl+C received, terminating all tasks.", flush=True)
        sys.exit(130)
    except Exception:
        print(f"[Main][API] Runtime error:\n{traceback.format_exc()}", flush=True)
        sys.exit(1)
