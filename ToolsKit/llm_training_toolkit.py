"""Organized LLM fine-tuning inspection and dataset utilities.

Public API
----------
ModelTokenizerReporter
    Hardware, model, LoRA/QLoRA, memory, tokenizer, and readiness reports.

DatasetTools
    Dataset text-length analysis and visualization.

The internal readiness engine separates measured, estimated, and runtime values.
It supports Google Colab, Kaggle, local Linux/Windows, and cloud runtimes.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import shutil
import socket
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import psutil
import torch

GIB = 1024**3
MIB = 1024**2


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------


def _gib(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value) / GIB, 3)


def _mib(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value) / MIB, 2)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _format_gib(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{_safe_float(value):.3f} GiB"


def _format_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "N/A"


def _command(args: list[str], timeout: int = 20) -> dict[str, Any]:
    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "ok": result.returncode == 0,
            "return_code": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "return_code": None,
            "stdout": "",
            "stderr": repr(exc),
        }


def _environment() -> str:
    checks = {
        "Google Colab": ("COLAB_RELEASE_TAG", "COLAB_GPU"),
        "Kaggle": ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE"),
        "AWS SageMaker": ("SAGEMAKER_JOB_NAME", "SM_TRAINING_ENV"),
        "Azure ML": ("AZUREML_RUN_ID", "AZURE_HTTP_USER_AGENT"),
        "Google Cloud": ("GOOGLE_CLOUD_PROJECT", "GCP_PROJECT"),
        "RunPod": ("RUNPOD_POD_ID",),
        "Paperspace": ("GRADIENT_RUN_ID", "PAPERSPACE_FQDN"),
        "Vast.ai": ("VAST_CONTAINERLABEL",),
    }
    for name, variables in checks.items():
        if any(variable in os.environ for variable in variables):
            return name
    if Path("/.dockerenv").exists():
        return "Docker or cloud container"
    return "Local machine or unknown environment"


def _object_to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    if hasattr(value, "to_dict"):
        try:
            converted = value.to_dict()
            if isinstance(converted, dict):
                return {str(k): v for k, v in converted.items()}
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        result = {}
        for key, item in vars(value).items():
            if key.startswith("_"):
                continue
            if isinstance(item, (str, int, float, bool, type(None), list, tuple, set)):
                result[key] = item
        return result
    return {"value": str(value)}


# -----------------------------------------------------------------------------
# I/O benchmarks
# -----------------------------------------------------------------------------


def _disk_io_speed(path: Path, size_mb: int) -> dict[str, Any]:
    """Measure approximate sequential write/read speed using a temporary file.

    The read result can be inflated by OS caching, so the report explicitly marks
    it as an approximate pipeline diagnostic rather than a disk specification.
    """
    test_bytes = max(16, int(size_mb)) * MIB
    temp_path: Optional[Path] = None

    try:
        if shutil.disk_usage(path).free < test_bytes * 2:
            return {"ok": False, "error": "Not enough free disk space."}

        block = os.urandom(min(4 * MIB, test_bytes))
        with tempfile.NamedTemporaryFile(dir=path, delete=False) as file:
            temp_path = Path(file.name)
            remaining = test_bytes
            write_start = time.perf_counter()
            while remaining:
                amount = min(len(block), remaining)
                file.write(block[:amount])
                remaining -= amount
            file.flush()
            os.fsync(file.fileno())
            write_elapsed = max(time.perf_counter() - write_start, 1e-9)

        read_bytes = 0
        read_start = time.perf_counter()
        with temp_path.open("rb", buffering=0) as file:
            while True:
                chunk = file.read(4 * MIB)
                if not chunk:
                    break
                read_bytes += len(chunk)
        read_elapsed = max(time.perf_counter() - read_start, 1e-9)

        return {
            "ok": True,
            "tested_mb": round(test_bytes / MIB, 2),
            "write_mib_per_second": round(test_bytes / MIB / write_elapsed, 2),
            "read_mib_per_second": round(read_bytes / MIB / read_elapsed, 2),
            "sample_quality": "approximate",
            "warning": (
                "The read result may be inflated by the operating-system cache. "
                "Use it to detect very slow storage, not as a hardware benchmark."
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": repr(exc)}
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _internet_speed(url: str, size_mb: int) -> dict[str, Any]:
    """Measure endpoint throughput and reject tiny samples as unreliable."""
    try:
        import requests
    except ImportError:
        return {"ok": False, "error": "Install requests: pip install requests"}

    limit = max(1, int(size_mb)) * MIB
    downloaded = 0

    try:
        start = time.perf_counter()
        with requests.get(url, stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            content_length = response.headers.get("content-length")
            for chunk in response.iter_content(MIB):
                if not chunk:
                    continue
                remaining = limit - downloaded
                downloaded += min(len(chunk), remaining)
                if downloaded >= limit:
                    break
        elapsed = max(time.perf_counter() - start, 1e-9)

        # A config.json file can be only a few KB. Such a sample mostly measures
        # connection latency and must not be treated as download bandwidth.
        reliable_sample = downloaded >= min(limit, 4 * MIB) and elapsed >= 0.05
        return {
            "ok": True,
            "url": url,
            "requested_mb": round(limit / MIB, 2),
            "downloaded_mb": round(downloaded / MIB, 3),
            "content_length_bytes": int(content_length) if content_length else None,
            "elapsed_seconds": round(elapsed, 3),
            "speed_mbps": round(downloaded * 8 / 1_000_000 / elapsed, 2),
            "speed_mib_per_second": round(downloaded / MIB / elapsed, 2),
            "reliable_sample": reliable_sample,
            "warning": (
                None
                if reliable_sample
                else "The downloaded file/sample was too small for a reliable speed result."
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": repr(exc), "url": url}


# -----------------------------------------------------------------------------
# GPU and model inspection
# -----------------------------------------------------------------------------


def _gpu_link_speed(size_mb: int = 64, repeats: int = 5) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return results

    requested = max(8, int(size_mb)) * MIB
    for source in range(torch.cuda.device_count()):
        for destination in range(source + 1, torch.cuda.device_count()):
            source_tensor = None
            destination_tensor = None
            try:
                source_free, _ = torch.cuda.mem_get_info(source)
                destination_free, _ = torch.cuda.mem_get_info(destination)
                test_bytes = min(
                    requested,
                    int(min(source_free, destination_free) * 0.05),
                )
                if test_bytes < 8 * MIB:
                    results.append(
                        {
                            "source": source,
                            "destination": destination,
                            "ok": False,
                            "error": "Insufficient free VRAM for the link test.",
                        }
                    )
                    continue

                source_tensor = torch.empty(
                    test_bytes, dtype=torch.uint8, device=f"cuda:{source}"
                )
                destination_tensor = torch.empty(
                    test_bytes, dtype=torch.uint8, device=f"cuda:{destination}"
                )

                for _ in range(2):
                    destination_tensor.copy_(source_tensor, non_blocking=True)
                    torch.cuda.synchronize(source)
                    torch.cuda.synchronize(destination)

                start = time.perf_counter()
                for _ in range(max(1, repeats)):
                    destination_tensor.copy_(source_tensor, non_blocking=True)
                torch.cuda.synchronize(source)
                torch.cuda.synchronize(destination)
                elapsed = max(time.perf_counter() - start, 1e-9)

                peer_access = None
                if hasattr(torch.cuda, "can_device_access_peer"):
                    peer_access = bool(
                        torch.cuda.can_device_access_peer(source, destination)
                    )

                results.append(
                    {
                        "source": source,
                        "destination": destination,
                        "ok": True,
                        "peer_access": peer_access,
                        "effective_bandwidth_gb_s": round(
                            test_bytes * max(1, repeats) / elapsed / 1_000_000_000,
                            2,
                        ),
                        "warning": (
                            "This is measured copy throughput, not the theoretical "
                            "PCIe or NVLink specification."
                        ),
                    }
                )
            except Exception as exc:
                results.append(
                    {
                        "source": source,
                        "destination": destination,
                        "ok": False,
                        "error": repr(exc),
                    }
                )
            finally:
                del source_tensor, destination_tensor
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    return results


def _infer_optimizer_state_bytes(optimizer_name: str) -> float:
    normalized = optimizer_name.lower().replace("-", "_")
    if "8bit" in normalized or "8_bit" in normalized:
        # Approximation for quantized first/second moments plus metadata.
        return 2.2
    if "sgd" in normalized and "momentum" not in normalized:
        return 0.0
    if "sgd" in normalized:
        return 4.0
    # Adam/AdamW: two FP32 moment tensors.
    return 8.0


def _detect_quantization(model: Any) -> dict[str, Any]:
    config = getattr(model, "config", None)
    quant_config = getattr(config, "quantization_config", None)
    quant_dict = _object_to_dict(quant_config)

    class_names = {type(parameter).__name__ for parameter in model.parameters()}
    class_names_lower = {name.lower() for name in class_names}

    loaded_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
    loaded_8bit = bool(getattr(model, "is_loaded_in_8bit", False))

    if not loaded_4bit:
        loaded_4bit = any("4bit" in name or "params4bit" in name for name in class_names_lower)
    if not loaded_8bit:
        loaded_8bit = any("int8" in name or "8bit" in name for name in class_names_lower)

    load_in_4bit = quant_dict.get("load_in_4bit")
    load_in_8bit = quant_dict.get("load_in_8bit")
    loaded_4bit = loaded_4bit or bool(load_in_4bit)
    loaded_8bit = loaded_8bit or bool(load_in_8bit)

    if loaded_4bit:
        detected = "4-bit"
    elif loaded_8bit:
        detected = "8-bit"
    else:
        detected = "not detected"

    compute_dtype = quant_dict.get("bnb_4bit_compute_dtype")
    if compute_dtype is not None:
        compute_dtype = str(compute_dtype)

    return {
        "detected": detected,
        "loaded_in_4bit": loaded_4bit,
        "loaded_in_8bit": loaded_8bit,
        "quantization_config": quant_dict,
        "compute_dtype": compute_dtype,
        "parameter_wrapper_classes": sorted(class_names),
    }


def _detect_peft(model: Any) -> dict[str, Any]:
    peft_config = getattr(model, "peft_config", None)
    is_peft = bool(peft_config)
    adapter_details: list[dict[str, Any]] = []

    if isinstance(peft_config, dict):
        for name, config in peft_config.items():
            config_dict = _object_to_dict(config)
            target_modules = config_dict.get("target_modules")
            if isinstance(target_modules, set):
                target_modules = sorted(target_modules)
            adapter_details.append(
                {
                    "name": str(name),
                    "peft_type": str(config_dict.get("peft_type", "Unknown")),
                    "r": config_dict.get("r"),
                    "lora_alpha": config_dict.get("lora_alpha"),
                    "lora_dropout": config_dict.get("lora_dropout"),
                    "target_modules": target_modules,
                    "bias": config_dict.get("bias"),
                    "use_dora": config_dict.get("use_dora"),
                }
            )
    elif peft_config is not None:
        is_peft = True
        adapter_details.append(_object_to_dict(peft_config))

    active_adapters: Any = None
    try:
        active_adapters = getattr(model, "active_adapters", None)
        if callable(active_adapters):
            active_adapters = active_adapters()
    except Exception:
        active_adapters = None

    return {
        "detected": is_peft,
        "active_adapters": active_adapters,
        "adapters": adapter_details,
        "model_class": type(model).__name__,
    }


def _inspect_loaded_model(model: Any) -> dict[str, Any]:
    total_parameters = 0
    trainable_parameters = 0
    parameter_storage_bytes = 0
    trainable_storage_bytes = 0
    dtype_parameter_counts: Counter[str] = Counter()
    dtype_storage_bytes: Counter[str] = Counter()
    device_storage_bytes: Counter[str] = Counter()
    trainable_names: list[str] = []

    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        storage = count * int(parameter.element_size())
        dtype_name = str(parameter.dtype).replace("torch.", "")
        device_name = str(parameter.device)

        total_parameters += count
        parameter_storage_bytes += storage
        dtype_parameter_counts[dtype_name] += count
        dtype_storage_bytes[dtype_name] += storage
        device_storage_bytes[device_name] += storage

        if parameter.requires_grad:
            trainable_parameters += count
            trainable_storage_bytes += storage
            if len(trainable_names) < 30:
                trainable_names.append(name)

    buffer_storage_bytes = sum(
        int(buffer.numel()) * int(buffer.element_size())
        for buffer in model.buffers()
    )

    quantization = _detect_quantization(model)
    peft = _detect_peft(model)
    trainable_percentage = (
        100.0 * trainable_parameters / total_parameters if total_parameters else 0.0
    )

    if peft["detected"] and quantization["loaded_in_4bit"]:
        detected_method = "QLoRA"
    elif peft["detected"]:
        detected_method = "LoRA/PEFT"
    elif trainable_percentage >= 90:
        detected_method = "Full fine-tuning"
    elif trainable_percentage == 0:
        detected_method = "Frozen model / inference only"
    else:
        detected_method = "Partial fine-tuning"

    config = getattr(model, "config", None)
    config_dtype = getattr(config, "torch_dtype", None)
    use_cache = getattr(config, "use_cache", None)
    gradient_checkpointing = bool(
        getattr(model, "is_gradient_checkpointing", False)
        or getattr(config, "gradient_checkpointing", False)
    )

    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map is not None:
        try:
            hf_device_map = {str(k): str(v) for k, v in hf_device_map.items()}
        except Exception:
            hf_device_map = str(hf_device_map)

    return {
        "source": "measured from loaded model",
        "model_class": type(model).__name__,
        "model_name_or_path": getattr(config, "_name_or_path", None),
        "total_parameters": total_parameters,
        "total_parameters_billions": round(total_parameters / 1e9, 4),
        "trainable_parameters": trainable_parameters,
        "trainable_percentage": round(trainable_percentage, 6),
        "measured_parameter_storage_bytes": parameter_storage_bytes,
        "measured_trainable_storage_bytes": trainable_storage_bytes,
        "measured_parameter_storage_gib": _gib(parameter_storage_bytes),
        "measured_trainable_storage_gib": _gib(trainable_storage_bytes),
        "measured_buffer_storage_gib": _gib(buffer_storage_bytes),
        "dtype_parameter_counts": dict(dtype_parameter_counts),
        "dtype_storage_gib": {
            key: _gib(value) for key, value in dtype_storage_bytes.items()
        },
        "device_storage_gib": {
            key: _gib(value) for key, value in device_storage_bytes.items()
        },
        "sample_trainable_parameter_names": trainable_names,
        "config_torch_dtype": str(config_dtype) if config_dtype is not None else None,
        "gradient_checkpointing_enabled": gradient_checkpointing,
        "use_cache": use_cache,
        "hf_device_map": hf_device_map,
        "quantization": quantization,
        "peft": peft,
        "detected_training_method": detected_method,
        "measurement_warning": (
            "Packed quantized tensors and wrapper metadata may not be represented "
            "perfectly by numel() multiplied by element_size()."
        ),
    }


def _gpu_precision_recommendation(device: dict[str, Any]) -> dict[str, Any]:
    major = int(device.get("compute_capability_major") or 0)
    framework_bf16 = device.get("framework_bf16_supported")
    native_bf16 = major >= 8

    if native_bf16:
        preferred = "BF16"
        training_flags = "bf16=True, fp16=False"
        qlora_compute_dtype = "torch.bfloat16"
        reason = "The GPU architecture has native BF16 support."
    else:
        preferred = "FP16"
        training_flags = "fp16=True, bf16=False"
        qlora_compute_dtype = "torch.float16"
        reason = (
            "The GPU architecture does not have native BF16 tensor-core support; "
            "FP16 is the safer default."
        )

    return {
        "preferred_training_precision": preferred,
        "training_flags": training_flags,
        "qlora_compute_dtype": qlora_compute_dtype,
        "native_bf16_supported": native_bf16,
        "framework_bf16_report": framework_bf16,
        "reason": reason,
    }


# -----------------------------------------------------------------------------
# Main inspection function
# -----------------------------------------------------------------------------


def inspect_training_resources(
    *,
    model: Any = None,
    model_name: Optional[str] = None,
    expected_training_method: str = "auto",
    total_parameter_count: Optional[int] = None,
    trainable_parameter_count: Optional[int] = None,
    weight_bits: int = 4,
    trainable_parameters_are_additional: bool = True,
    trainable_parameter_bytes: int = 4,
    gradient_bytes_per_trainable_parameter: float = 4.0,
    optimizer_name: str = "adamw",
    optimizer_state_bytes_per_trainable_parameter: Optional[float] = None,
    per_device_batch_size: Optional[int] = None,
    sequence_length: Optional[int] = None,
    gradient_accumulation_steps: int = 1,
    gradient_checkpointing: Optional[bool] = None,
    packing: Optional[bool] = None,
    dataloader_num_workers: Optional[int] = None,
    reserve_vram_ratio: float = 0.15,
    storage_path: str | Path = ".",
    run_disk_test: bool = True,
    disk_test_size_mb: int = 128,
    internet_test_url: Optional[str] = None,
    internet_test_size_mb: int = 32,
    benchmark_gpu_links: bool = True,
    training_step_fn: Optional[Callable[[], Any]] = None,
    probe_steps: int = 2,
    save_json_path: Optional[str | Path] = "resource_report.json",
    print_raw_json: bool = False,
) -> dict[str, Any]:
    """Inspect hardware, model setup, and LoRA/QLoRA training readiness.

    Pass ``model`` after loading and applying LoRA/QLoRA to obtain the most useful
    model diagnostics. Pass ``training_step_fn`` to measure a real forward +
    backward + optimizer-step CUDA peak.
    """
    expected_training_method = expected_training_method.lower().strip()
    allowed_methods = {"auto", "lora", "qlora", "full", "partial"}
    if expected_training_method not in allowed_methods:
        raise ValueError(
            f"expected_training_method must be one of {sorted(allowed_methods)}"
        )
    if weight_bits not in {4, 8, 16, 32}:
        raise ValueError("weight_bits must be one of: 4, 8, 16, 32.")
    if not 0 < reserve_vram_ratio < 0.5:
        raise ValueError("reserve_vram_ratio must be between 0 and 0.5.")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1.")
    if probe_steps < 1:
        raise ValueError("probe_steps must be at least 1.")

    path = Path(storage_path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)

    ram = psutil.virtual_memory()
    swap = psutil.swap_memory()
    disk = shutil.disk_usage(path)
    cpu_frequency = psutil.cpu_freq()

    # GPU inventory
    gpu_devices: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            used_bytes = total_bytes - free_bytes
            safe_limit = int(total_bytes * (1.0 - reserve_vram_ratio))
            headroom = total_bytes - safe_limit

            try:
                with torch.cuda.device(index):
                    framework_bf16 = bool(torch.cuda.is_bf16_supported())
            except Exception:
                framework_bf16 = None

            device_info = {
                "index": index,
                "name": properties.name,
                "compute_capability": f"{properties.major}.{properties.minor}",
                "compute_capability_major": properties.major,
                "compute_capability_minor": properties.minor,
                "multiprocessor_count": getattr(properties, "multi_processor_count", None),
                "total_vram_gib": _gib(total_bytes),
                "free_vram_now_gib": _gib(free_bytes),
                "used_vram_now_gib": _gib(used_bytes),
                "framework_bf16_supported": framework_bf16,
                "recommended_headroom_gib": _gib(headroom),
                "safe_vram_limit_gib": _gib(safe_limit),
                "safe_additional_vram_now_gib": _gib(max(0, safe_limit - used_bytes)),
                "pytorch_allocated_now_gib": _gib(torch.cuda.memory_allocated(index)),
                "pytorch_reserved_now_gib": _gib(torch.cuda.memory_reserved(index)),
            }
            device_info["precision_recommendation"] = _gpu_precision_recommendation(
                device_info
            )
            gpu_devices.append(device_info)

    gpu_count = len(gpu_devices)
    effective_batch_size = None
    if per_device_batch_size is not None:
        effective_batch_size = (
            int(per_device_batch_size)
            * int(gradient_accumulation_steps)
            * max(gpu_count, 1)
        )

    # Model inspection or pre-load estimate
    model_info: Optional[dict[str, Any]] = None
    measured_model_bytes: Optional[float] = None
    measured_trainable_bytes: Optional[float] = None

    if model is not None:
        model_info = _inspect_loaded_model(model)
        total_parameter_count = int(model_info["total_parameters"])
        trainable_parameter_count = int(model_info["trainable_parameters"])
        measured_model_bytes = float(model_info["measured_parameter_storage_bytes"])
        measured_trainable_bytes = float(model_info["measured_trainable_storage_bytes"])
        if gradient_checkpointing is None:
            gradient_checkpointing = bool(
                model_info.get("gradient_checkpointing_enabled")
            )
    elif total_parameter_count is not None:
        estimated_trainable_percentage = None
        if trainable_parameter_count is not None and total_parameter_count:
            denominator = total_parameter_count + (
                trainable_parameter_count if trainable_parameters_are_additional else 0
            )
            estimated_trainable_percentage = round(
                100 * trainable_parameter_count / max(denominator, 1), 6
            )

        if expected_training_method == "auto":
            if weight_bits == 4 and trainable_parameter_count:
                planned_method = "QLoRA estimate"
            elif trainable_parameter_count and trainable_parameter_count < total_parameter_count * 0.1:
                planned_method = "LoRA/partial fine-tuning estimate"
            else:
                planned_method = "Unspecified estimate"
        else:
            planned_method = f"{expected_training_method.upper()} plan"

        model_info = {
            "source": "user-supplied pre-load estimate",
            "model_name_or_path": model_name,
            "total_parameters": int(total_parameter_count),
            "total_parameters_billions": round(total_parameter_count / 1e9, 4),
            "trainable_parameters": (
                int(trainable_parameter_count)
                if trainable_parameter_count is not None
                else None
            ),
            "trainable_percentage": estimated_trainable_percentage,
            "detected_training_method": planned_method,
            "quantization": {
                "detected": f"planned {weight_bits}-bit weights",
                "loaded_in_4bit": False,
                "loaded_in_8bit": False,
                "compute_dtype": None,
            },
            "peft": {"detected": None, "adapters": []},
            "measurement_warning": (
                "The model is not loaded. Parameter counts and memory values are estimates."
            ),
        }

    if optimizer_state_bytes_per_trainable_parameter is None:
        optimizer_state_bytes_per_trainable_parameter = _infer_optimizer_state_bytes(
            optimizer_name
        )

    # Correct static estimate: loaded model storage already includes its trainable
    # parameters, so do not add trainable parameter storage a second time.
    if model is not None:
        model_weights_bytes = measured_model_bytes
        additional_trainable_weights_bytes = 0.0
        trainable_weights_note = (
            "Included inside measured model storage; not added again to the subtotal."
        )
        estimate_source = "measured model storage plus estimated training states"
    else:
        model_weights_bytes = (
            float(total_parameter_count) * weight_bits / 8
            if total_parameter_count is not None
            else None
        )
        additional_trainable_weights_bytes = (
            float(trainable_parameter_count) * trainable_parameter_bytes
            if trainable_parameter_count is not None
            and trainable_parameters_are_additional
            else 0.0
        )
        trainable_weights_note = (
            "Added as adapter weights because trainable_parameters_are_additional=True."
            if trainable_parameters_are_additional
            else "Assumed to be included in the supplied total parameter count."
        )
        estimate_source = "pre-load parameter estimate"

    gradient_bytes = (
        float(trainable_parameter_count) * gradient_bytes_per_trainable_parameter
        if trainable_parameter_count is not None
        else None
    )
    optimizer_bytes = (
        float(trainable_parameter_count)
        * float(optimizer_state_bytes_per_trainable_parameter)
        if trainable_parameter_count is not None
        else None
    )
    input_bytes = (
        int(per_device_batch_size) * int(sequence_length) * 24
        if per_device_batch_size is not None and sequence_length is not None
        else None
    )

    known_components = [
        model_weights_bytes,
        additional_trainable_weights_bytes,
        gradient_bytes,
        optimizer_bytes,
        input_bytes,
    ]
    static_total = (
        sum(float(value) for value in known_components if value is not None)
        if any(value is not None for value in known_components)
        else None
    )

    # Real training-step probe
    peak_probe: Optional[dict[str, Any]] = None
    if training_step_fn is not None:
        if not torch.cuda.is_available():
            peak_probe = {
                "ok": False,
                "completed_steps": 0,
                "error": "CUDA is not available.",
                "devices": [],
            }
        else:
            gc.collect()
            baseline: dict[int, dict[str, float]] = {}
            for index in range(torch.cuda.device_count()):
                with torch.cuda.device(index):
                    torch.cuda.empty_cache()
                    baseline[index] = {
                        "allocated_gib": _safe_float(
                            _gib(torch.cuda.memory_allocated(index))
                        ),
                        "reserved_gib": _safe_float(
                            _gib(torch.cuda.memory_reserved(index))
                        ),
                    }
                    torch.cuda.reset_peak_memory_stats(index)

            completed_steps = 0
            probe_error = None
            outputs: list[Any] = []
            try:
                for _ in range(probe_steps):
                    value = training_step_fn()
                    if isinstance(value, (int, float)):
                        outputs.append(float(value))
                    completed_steps += 1
                for index in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(index)
            except Exception as exc:
                probe_error = repr(exc)
                for index in range(torch.cuda.device_count()):
                    try:
                        torch.cuda.synchronize(index)
                    except Exception:
                        pass

            probe_devices = []
            for index in range(torch.cuda.device_count()):
                peak_allocated = _safe_float(
                    _gib(torch.cuda.max_memory_allocated(index))
                )
                peak_reserved = _safe_float(
                    _gib(torch.cuda.max_memory_reserved(index))
                )
                base_allocated = baseline[index]["allocated_gib"]
                base_reserved = baseline[index]["reserved_gib"]
                probe_devices.append(
                    {
                        "gpu_index": index,
                        "baseline_allocated_gib": base_allocated,
                        "baseline_reserved_gib": base_reserved,
                        "peak_allocated_gib": peak_allocated,
                        "peak_reserved_gib": peak_reserved,
                        "incremental_peak_allocated_gib": round(
                            max(0.0, peak_allocated - base_allocated), 3
                        ),
                        "incremental_peak_reserved_gib": round(
                            max(0.0, peak_reserved - base_reserved), 3
                        ),
                        "current_allocated_gib": _gib(
                            torch.cuda.memory_allocated(index)
                        ),
                        "current_reserved_gib": _gib(
                            torch.cuda.memory_reserved(index)
                        ),
                    }
                )

            peak_probe = {
                "ok": probe_error is None,
                "completed_steps": completed_steps,
                "error": probe_error,
                "returned_numeric_values": outputs,
                "devices": probe_devices,
                "confidence_note": (
                    "Use a representative longest batch. The first optimizer step "
                    "is important because optimizer states may be created lazily."
                ),
            }

    report = {
        "report_version": "2.0",
        "generated_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system": {
            "environment": _environment(),
            "hostname": socket.gethostname(),
            "operating_system": platform.platform(),
            "python_version": platform.python_version(),
        },
        "cpu": {
            "processor": platform.processor() or platform.machine() or "Unknown",
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "current_frequency_mhz": (
                round(cpu_frequency.current, 2) if cpu_frequency else None
            ),
            "maximum_frequency_mhz": (
                round(cpu_frequency.max, 2) if cpu_frequency else None
            ),
        },
        "ram": {
            "total_gib": _gib(ram.total),
            "available_gib": _gib(ram.available),
            "used_percent": ram.percent,
            "swap_total_gib": _gib(swap.total),
            "swap_used_gib": _gib(swap.used),
        },
        "storage": {
            "path": str(path),
            "total_gib": _gib(disk.total),
            "free_gib": _gib(disk.free),
            "used_gib": _gib(disk.used),
            "io_test": (
                _disk_io_speed(path, disk_test_size_mb) if run_disk_test else None
            ),
        },
        "internet": (
            _internet_speed(internet_test_url, internet_test_size_mb)
            if internet_test_url
            else {"skipped": True, "reason": "No URL was provided."}
        ),
        "gpu": {
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": gpu_count,
            "pytorch_version": torch.__version__,
            "pytorch_cuda_build": torch.version.cuda,
            "cudnn_version": (
                torch.backends.cudnn.version()
                if torch.backends.cudnn.is_available()
                else None
            ),
            "devices": gpu_devices,
            "nvidia_smi": _command(["nvidia-smi"]),
            "topology": _command(["nvidia-smi", "topo", "-m"]),
            "nvlink_status": _command(["nvidia-smi", "nvlink", "--status"]),
            "measured_link_speed": (
                _gpu_link_speed() if benchmark_gpu_links else []
            ),
        },
        "training_plan": {
            "expected_training_method": expected_training_method,
            "model_name": model_name,
            "weight_bits_for_estimate": weight_bits,
            "optimizer_name": optimizer_name,
            "optimizer_state_bytes_per_trainable_parameter": (
                optimizer_state_bytes_per_trainable_parameter
            ),
            "per_device_batch_size": per_device_batch_size,
            "sequence_length": sequence_length,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "effective_batch_size": effective_batch_size,
            "effective_batch_formula": (
                "per_device_batch_size × gradient_accumulation_steps × GPU_count"
            ),
            "gradient_checkpointing": gradient_checkpointing,
            "packing": packing,
            "dataloader_num_workers": dataloader_num_workers,
            "reserve_vram_ratio": reserve_vram_ratio,
        },
        "model": model_info,
        "memory_estimate": {
            "source": estimate_source,
            "model_weights_gib": _gib(model_weights_bytes),
            "additional_trainable_weights_gib": _gib(
                additional_trainable_weights_bytes
            ),
            "additional_trainable_weights_note": trainable_weights_note,
            "gradients_gib": _gib(gradient_bytes),
            "optimizer_states_gib": _gib(optimizer_bytes),
            "input_batch_tensors_gib": _gib(input_bytes),
            "known_static_subtotal_gib": _gib(static_total),
            "activations_gib": None,
            "temporary_cuda_buffers_gib": None,
            "not_included": [
                "activations",
                "attention workspaces",
                "temporary CUDA buffers",
                "allocator fragmentation",
                "evaluation/generation KV cache",
                "checkpoint serialization overhead",
            ],
            "important": (
                "The subtotal is not a peak-VRAM prediction. Use a real training "
                "probe to include runtime-dependent memory."
            ),
        },
        "weight_only_reference": [
            {
                "model": label,
                "parameters": parameters,
                "fp16_or_bf16_gib": _gib(parameters * 2),
                "int8_gib": _gib(parameters),
                "int4_gib": _gib(parameters / 2),
                "warning": "Weights only; this is not total training memory.",
            }
            for label, parameters in [
                ("0.5B", 500_000_000),
                ("1.5B", 1_500_000_000),
                ("3B", 3_000_000_000),
                ("7B", 7_000_000_000),
                ("14B", 14_000_000_000),
            ]
        ],
        "cuda_peak_probe": peak_probe,
    }

    if save_json_path:
        output = Path(save_json_path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        report["saved_json_path"] = str(output)

    if print_raw_json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))

    return report


# -----------------------------------------------------------------------------
# Human-readable decision report
# -----------------------------------------------------------------------------


def _add_unique(items: list[str], value: str) -> None:
    if value and value not in items:
        items.append(value)


def _method_mismatch(
    expected: str, model: dict[str, Any]
) -> Optional[str]:
    if expected == "auto" or not model:
        return None
    if not str(model.get("source", "")).startswith("measured"):
        # Before the model is loaded, PEFT and quantization cannot be verified.
        return None

    detected = str(model.get("detected_training_method", "")).lower()
    quant = model.get("quantization", {}) or {}
    peft = model.get("peft", {}) or {}

    if expected == "qlora":
        if not peft.get("detected") or not quant.get("loaded_in_4bit"):
            return (
                "QLoRA was expected, but the loaded model is not both PEFT-enabled "
                "and detected as 4-bit."
            )
    elif expected == "lora":
        if not peft.get("detected"):
            return "LoRA was expected, but no PEFT adapter was detected."
    elif expected == "full":
        if "full" not in detected:
            return (
                "Full fine-tuning was expected, but the detected trainable setup "
                "does not look like full fine-tuning."
            )
    elif expected == "partial":
        if "partial" not in detected and "lora" not in detected:
            return "Partial fine-tuning was expected, but the setup does not match it."
    return None


def build_training_readiness_report(
    report: dict[str, Any],
    *,
    title: str = "LLM Training Readiness Report",
    minimum_vram_headroom_gib: float = 1.0,
) -> str:
    """Convert the raw report into a concise, decision-oriented English report."""

    lines: list[str] = []
    critical: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    actions: list[str] = []

    system = report.get("system", {}) or {}
    cpu = report.get("cpu", {}) or {}
    ram = report.get("ram", {}) or {}
    storage = report.get("storage", {}) or {}
    internet = report.get("internet", {}) or {}
    gpu = report.get("gpu", {}) or {}
    plan = report.get("training_plan", {}) or {}
    model = report.get("model", {}) or {}
    memory = report.get("memory_estimate", {}) or {}
    probe = report.get("cuda_peak_probe")
    devices = gpu.get("devices", []) or []
    cuda_available = bool(gpu.get("cuda_available"))

    def section(name: str) -> None:
        lines.append("")
        lines.append("=" * 88)
        lines.append(name)
        lines.append("=" * 88)

    # Core validation and decision inputs
    expected_method = str(plan.get("expected_training_method", "auto"))
    mismatch = _method_mismatch(expected_method, model)
    if mismatch:
        _add_unique(critical, mismatch)
        _add_unique(actions, "Fix the LoRA/QLoRA setup, then regenerate this report.")

    if not cuda_available:
        _add_unique(critical, "No CUDA GPU was detected.")
        _add_unique(actions, "Select a CUDA GPU runtime before training.")

    model_source = str(model.get("source", "No model information"))
    loaded_model = model_source.startswith("measured")
    trainable_percentage = _safe_float(model.get("trainable_percentage"), -1)
    detected_method = model.get("detected_training_method", "Unknown")

    if expected_method == "qlora" and int(plan.get("weight_bits_for_estimate") or 0) != 4 and not loaded_model:
        _add_unique(critical, "QLoRA was selected, but the pre-load plan is not configured for 4-bit base weights.")
        _add_unique(actions, "Set weight_bits=4 and use a 4-bit BitsAndBytesConfig for the base model.")

    if loaded_model and trainable_percentage == 0:
        _add_unique(critical, "The loaded model has zero trainable parameters.")
        _add_unique(actions, "Enable the intended adapters or unfreeze the intended parameters.")

    if loaded_model and trainable_percentage >= 90 and expected_method != "full":
        _add_unique(
            warnings,
            "Nearly all loaded-model parameters are trainable, so this is full fine-tuning rather than a parameter-efficient setup.",
        )
        _add_unique(actions, "Confirm that full fine-tuning is intentional; otherwise apply PEFT before creating the optimizer.")

    if loaded_model and expected_method in {"lora", "qlora"} and trainable_percentage > 5:
        _add_unique(
            warnings,
            f"{trainable_percentage:.3f}% of the loaded model is trainable, which is unusually high for {expected_method.upper()}.",
        )
        _add_unique(actions, "Run model.print_trainable_parameters() and inspect requires_grad flags.")

    if loaded_model and model.get("use_cache") is True:
        _add_unique(warnings, "model.config.use_cache is True during a training-readiness check.")
        _add_unique(actions, "Set model.config.use_cache = False before training.")

    planned_sequence = int(plan.get("sequence_length") or 0)
    planned_checkpointing = plan.get("gradient_checkpointing")
    if planned_sequence >= 1024 and planned_checkpointing is False:
        _add_unique(
            warnings,
            "Gradient checkpointing is disabled for a long planned sequence length.",
        )
        _add_unique(actions, "Enable gradient checkpointing if VRAM is limited.")

    if plan.get("per_device_batch_size") is None or plan.get("sequence_length") is None:
        _add_unique(notes, "Batch size or sequence length is missing, so input and activation planning is incomplete.")

    # Static memory assessment
    static_total = _safe_float(memory.get("known_static_subtotal_gib"))
    smallest_safe_limit = (
        min(_safe_float(d.get("safe_vram_limit_gib"), float("inf")) for d in devices)
        if devices
        else 0.0
    )
    static_ratio = static_total / smallest_safe_limit if smallest_safe_limit else 0.0
    if devices and static_total:
        if static_total > smallest_safe_limit:
            _add_unique(
                critical,
                "The known static-memory subtotal already exceeds the configured safe VRAM budget.",
            )
            _add_unique(actions, "Use QLoRA, a smaller model, or a sharded/offloaded strategy.")
        elif static_ratio >= 0.75:
            _add_unique(
                warnings,
                "Known static memory consumes at least 75% of the safe VRAM budget before activations are included.",
            )
            _add_unique(actions, "Reduce micro-batch size or sequence length and enable gradient checkpointing.")

    # Real probe assessment
    probe_passed = bool(probe and probe.get("ok"))
    probe_failed = bool(probe is not None and not probe.get("ok"))
    lowest_probe_headroom: Optional[float] = None

    if probe_failed:
        error = str(probe.get("error", "Unknown error"))
        _add_unique(critical, f"The real training probe failed: {error}")
        _add_unique(actions, "Resolve the probe error before starting a long training run.")

    if probe_passed:
        device_by_index = {d.get("index"): d for d in devices}
        headrooms = []
        for peak in probe.get("devices", []) or []:
            device = device_by_index.get(peak.get("gpu_index"), {})
            safe_limit = _safe_float(device.get("safe_vram_limit_gib"))
            peak_reserved = _safe_float(peak.get("peak_reserved_gib"))
            headroom = safe_limit - peak_reserved
            headrooms.append(headroom)
            if headroom < 0:
                _add_unique(
                    critical,
                    f"GPU {peak.get('gpu_index')} exceeded the configured safe VRAM budget during the probe.",
                )
            elif headroom < minimum_vram_headroom_gib:
                _add_unique(
                    warnings,
                    f"GPU {peak.get('gpu_index')} has only {headroom:.2f} GiB of safe headroom after the probe.",
                )
                _add_unique(actions, "Lower the micro-batch size or sequence length before training.")
        if headrooms:
            lowest_probe_headroom = min(headrooms)

    if probe is None:
        _add_unique(
            warnings,
            "No real training step was measured, so activations and CUDA temporary buffers are still unknown.",
        )
        _add_unique(
            actions,
            "Run a 2-3 step probe with a batch near the maximum expected sequence length.",
        )

    # RAM, disk, internet
    available_ram = _safe_float(ram.get("available_gib"))
    if available_ram < 8:
        _add_unique(warnings, "Available system RAM is below 8 GiB.")
        _add_unique(actions, "Avoid loading the full dataset into RAM and limit preprocessing workers.")

    free_storage = _safe_float(storage.get("free_gib"))
    if free_storage < 20:
        _add_unique(warnings, "Free storage is below 20 GiB.")
        _add_unique(actions, "Limit saved checkpoints and clear unused model/dataset caches.")

    if internet.get("ok"):
        if not internet.get("reliable_sample"):
            _add_unique(
                notes,
                "The internet-speed result is not reliable because the downloaded sample was too small.",
            )
        elif _safe_float(internet.get("speed_mbps")) < 20:
            _add_unique(warnings, "Measured download throughput is below 20 Mbps.")
            _add_unique(actions, "Cache the model and dataset after the first download.")

    # Precision recommendation
    preferred_precision = "Unknown"
    precision_flags = "N/A"
    qlora_compute_dtype = "N/A"
    if devices:
        precision = devices[0].get("precision_recommendation", {}) or {}
        preferred_precision = precision.get("preferred_training_precision", "Unknown")
        precision_flags = precision.get("training_flags", "N/A")
        qlora_compute_dtype = precision.get("qlora_compute_dtype", "N/A")

        if (
            precision.get("framework_bf16_report") is True
            and precision.get("native_bf16_supported") is False
        ):
            _add_unique(
                notes,
                "PyTorch reports BF16 availability, but this GPU architecture lacks native BF16 tensor-core support; FP16 remains the safer default.",
            )

    # Executive status: do not claim ready without a successful real probe.
    if critical:
        status = "NOT READY"
        confidence = "High" if probe_failed or mismatch else "Medium"
        primary_message = critical[0]
    elif probe_passed:
        if lowest_probe_headroom is not None and lowest_probe_headroom < minimum_vram_headroom_gib:
            status = "READY WITH CHANGES"
            confidence = "High"
            primary_message = "The probe ran, but the VRAM safety margin is too small."
        else:
            status = "READY TO TRAIN"
            confidence = "High"
            primary_message = "The real training probe completed within the configured VRAM safety budget."
    elif cuda_available and model:
        status = "PRELIMINARY FIT - RUN PROBE"
        confidence = "Medium" if loaded_model else "Low"
        primary_message = "The known values look usable, but runtime memory has not been measured."
    elif cuda_available:
        status = "HARDWARE READY - MODEL NOT CHECKED"
        confidence = "Low"
        primary_message = "The GPU is available, but model configuration was not inspected."
    else:
        status = "NOT READY"
        confidence = "High"
        primary_message = "A CUDA GPU is required for practical LoRA/QLoRA training."

    lines.append("=" * 88)
    lines.append(title)
    lines.append("=" * 88)
    lines.append(f"Generated      : {report.get('generated_at_local', 'Unknown')}")
    lines.append(f"Environment    : {system.get('environment', 'Unknown')}")
    lines.append(f"Status         : {status}")
    lines.append(f"Confidence     : {confidence}")
    lines.append(f"Main conclusion: {primary_message}")

    section("1. TRAINING PLAN")
    lines.append(f"Expected method        : {expected_method.upper()}")
    lines.append(f"Detected/planned method: {detected_method}")
    lines.append(f"Model                  : {model.get('model_name_or_path') or plan.get('model_name') or 'Not supplied'}")
    lines.append(f"Micro-batch / GPU      : {plan.get('per_device_batch_size', 'N/A')}")
    lines.append(f"Sequence length        : {plan.get('sequence_length', 'N/A')}")
    lines.append(f"Gradient accumulation  : {plan.get('gradient_accumulation_steps', 'N/A')}")
    lines.append(f"Effective batch size   : {plan.get('effective_batch_size', 'N/A')}")
    lines.append(f"Optimizer              : {plan.get('optimizer_name', 'N/A')}")
    lines.append(f"Gradient checkpointing : {plan.get('gradient_checkpointing', 'Unknown')}")
    lines.append(f"Packing                : {plan.get('packing', 'Unknown')}")
    lines.append(
        "How to use this: micro-batch and sequence length control peak activation memory; "
        "gradient accumulation raises effective batch size without storing all samples at once."
    )

    section("2. SYSTEM RESOURCES")
    lines.append(
        f"CPU      : {cpu.get('processor', 'Unknown')} | "
        f"{cpu.get('physical_cores', 'N/A')} physical / {cpu.get('logical_cores', 'N/A')} logical cores"
    )
    lines.append(
        f"RAM      : {_format_gib(ram.get('total_gib'))} total | "
        f"{_format_gib(ram.get('available_gib'))} available | {ram.get('used_percent', 'N/A')}% used"
    )
    lines.append(
        f"Storage  : {_format_gib(storage.get('free_gib'))} free of {_format_gib(storage.get('total_gib'))}"
    )
    io_test = storage.get("io_test")
    if isinstance(io_test, dict) and io_test.get("ok"):
        lines.append(
            f"Disk I/O : {io_test.get('read_mib_per_second')} MiB/s read | "
            f"{io_test.get('write_mib_per_second')} MiB/s write (approximate)"
        )
    else:
        lines.append("Disk I/O : Not measured")

    if internet.get("ok"):
        reliability = "reliable" if internet.get("reliable_sample") else "unreliable small sample"
        lines.append(
            f"Internet : {internet.get('speed_mbps')} Mbps | downloaded "
            f"{internet.get('downloaded_mb')} MiB | {reliability}"
        )
    else:
        lines.append("Internet : Not measured")

    logical_cores = int(cpu.get("logical_cores") or 1)
    if available_ram < 8:
        suggested_workers = max(0, min(1, logical_cores - 1))
    elif available_ram < 16:
        suggested_workers = max(0, min(2, logical_cores - 1))
    else:
        suggested_workers = max(0, min(4, logical_cores - 1))
    lines.append(
        f"Practical use: start with dataloader_num_workers={suggested_workers}; "
        "increase only if GPU utilization is low and RAM remains stable."
    )

    section("3. GPU AND PRECISION")
    lines.append(f"CUDA available : {cuda_available}")
    lines.append(f"GPU count      : {gpu.get('gpu_count', 0)}")
    lines.append(f"PyTorch/CUDA   : {gpu.get('pytorch_version', 'Unknown')} / {gpu.get('pytorch_cuda_build', 'Unknown')}")

    for device in devices:
        precision = device.get("precision_recommendation", {}) or {}
        lines.append("")
        lines.append(f"GPU {device.get('index')}: {device.get('name', 'Unknown')}")
        lines.append(f"  Compute capability   : {device.get('compute_capability', 'Unknown')}")
        lines.append(f"  Total VRAM           : {_format_gib(device.get('total_vram_gib'))}")
        lines.append(f"  Free VRAM now        : {_format_gib(device.get('free_vram_now_gib'))}")
        lines.append(f"  Safe training budget : {_format_gib(device.get('safe_vram_limit_gib'))}")
        lines.append(f"  Safety reserve       : {_format_gib(device.get('recommended_headroom_gib'))}")
        lines.append(f"  Native BF16          : {precision.get('native_bf16_supported', 'Unknown')}")
        lines.append(f"  PyTorch BF16 report  : {precision.get('framework_bf16_report', 'Unknown')}")
        lines.append(f"  Preferred precision  : {precision.get('preferred_training_precision', 'Unknown')}")

    lines.append("")
    lines.append(f"Recommended Trainer flags : {precision_flags}")
    lines.append(f"Recommended QLoRA compute : bnb_4bit_compute_dtype={qlora_compute_dtype}")
    lines.append(
        "How to use this: compare the real peak-reserved memory with the safe training budget, "
        "not with total VRAM."
    )

    section("4. MODEL AND FINE-TUNING METHOD")
    if not model:
        lines.append("No model information was supplied.")
    else:
        lines.append(f"Information source      : {model_source}")
        lines.append(f"Total parameters        : {_format_int(model.get('total_parameters'))}")
        lines.append(f"Trainable parameters    : {_format_int(model.get('trainable_parameters'))}")
        lines.append(f"Trainable percentage    : {model.get('trainable_percentage', 'N/A')}%")
        lines.append(f"Detected method         : {detected_method}")
        quant = model.get("quantization", {}) or {}
        peft = model.get("peft", {}) or {}
        lines.append(f"Quantization            : {quant.get('detected', 'Unknown')}")
        lines.append(f"PEFT adapter detected   : {peft.get('detected', 'Unknown')}")
        if model.get("config_torch_dtype"):
            lines.append(f"Model config dtype      : {model.get('config_torch_dtype')}")
        if model.get("dtype_storage_gib"):
            lines.append(f"Parameter dtypes        : {model.get('dtype_storage_gib')}")
        if model.get("device_storage_gib"):
            lines.append(f"Parameter placement     : {model.get('device_storage_gib')}")
        if peft.get("adapters"):
            for adapter in peft.get("adapters", []):
                lines.append(
                    "Adapter                  : "
                    f"name={adapter.get('name')} | r={adapter.get('r')} | "
                    f"alpha={adapter.get('lora_alpha')} | DoRA={adapter.get('use_dora')}"
                )
        lines.append(
            "How to use this: for LoRA/QLoRA, only a small fraction should normally be trainable. "
            "A value near 100% indicates full fine-tuning unless that was intentional."
        )

    section("5. MEMORY ESTIMATE - KNOWN COMPONENTS")
    lines.append(f"Estimate source             : {memory.get('source', 'Unknown')}")
    lines.append(f"Model/adapter storage       : {_format_gib(memory.get('model_weights_gib'))}")
    lines.append(f"Additional adapter weights  : {_format_gib(memory.get('additional_trainable_weights_gib'))}")
    lines.append(f"Gradients                   : {_format_gib(memory.get('gradients_gib'))}")
    lines.append(f"Optimizer states            : {_format_gib(memory.get('optimizer_states_gib'))}")
    lines.append(f"Input IDs/masks/labels      : {_format_gib(memory.get('input_batch_tensors_gib'))}")
    lines.append(f"Known static subtotal       : {_format_gib(memory.get('known_static_subtotal_gib'))}")
    if smallest_safe_limit:
        lines.append(f"Smallest safe GPU budget    : {smallest_safe_limit:.3f} GiB")
        lines.append(f"Static subtotal / budget    : {static_ratio * 100:.1f}%")
    lines.append("Not included                : activations, attention workspaces, temporary CUDA buffers,")
    lines.append("                              fragmentation, evaluation/generation KV cache, save overhead")
    lines.append(
        "How to use this: the subtotal is a lower-bound planning number, not a promise that training will fit."
    )
    references = {
        item.get("model"): item for item in report.get("weight_only_reference", []) or []
    }
    if "7B" in references and "14B" in references:
        ref7 = references["7B"]
        ref14 = references["14B"]
        lines.append("")
        lines.append("Weight-only reference (not training memory):")
        lines.append(
            f"  7B  : FP16/BF16={ref7.get('fp16_or_bf16_gib')} GiB | "
            f"INT8={ref7.get('int8_gib')} GiB | INT4={ref7.get('int4_gib')} GiB"
        )
        lines.append(
            f"  14B : FP16/BF16={ref14.get('fp16_or_bf16_gib')} GiB | "
            f"INT8={ref14.get('int8_gib')} GiB | INT4={ref14.get('int4_gib')} GiB"
        )
        lines.append(
            "Use this only to compare weight loading. Activations and training states can make the real requirement much larger."
        )

    section("6. REAL TRAINING MEMORY PROBE")
    if probe is None:
        lines.append("Status     : NOT RUN")
        lines.append("Meaning    : peak training VRAM is still unknown.")
        lines.append("Required   : pass training_step_fn and use probe_steps=2 or 3.")
    elif not probe.get("ok"):
        lines.append("Status     : FAILED")
        lines.append(f"Completed  : {probe.get('completed_steps', 0)} steps")
        lines.append(f"Error      : {probe.get('error')}")
    else:
        lines.append("Status     : SUCCESS")
        lines.append(f"Completed  : {probe.get('completed_steps', 0)} steps")
        for peak in probe.get("devices", []) or []:
            device = next(
                (d for d in devices if d.get("index") == peak.get("gpu_index")),
                {},
            )
            safe_limit = _safe_float(device.get("safe_vram_limit_gib"))
            peak_reserved = _safe_float(peak.get("peak_reserved_gib"))
            headroom = safe_limit - peak_reserved
            lines.append("")
            lines.append(f"GPU {peak.get('gpu_index')}:")
            lines.append(f"  Baseline reserved       : {_format_gib(peak.get('baseline_reserved_gib'))}")
            lines.append(f"  Peak allocated          : {_format_gib(peak.get('peak_allocated_gib'))}")
            lines.append(f"  Peak reserved           : {_format_gib(peak.get('peak_reserved_gib'))}")
            lines.append(f"  Incremental peak reserve: {_format_gib(peak.get('incremental_peak_reserved_gib'))}")
            lines.append(f"  Safe headroom after peak: {headroom:.3f} GiB")
        lines.append(
            "How to use this: repeat the probe with a near-maximum-length batch and also test evaluation and generation."
        )

    section("7. RISKS AND FINDINGS")
    if critical:
        lines.append("Critical:")
        for item in critical:
            lines.append(f"  - {item}")
    if warnings:
        lines.append("Warnings:")
        for item in warnings:
            lines.append(f"  - {item}")
    if notes:
        lines.append("Notes:")
        for item in notes:
            lines.append(f"  - {item}")
    if not critical and not warnings and not notes:
        lines.append("No major issue was detected in the available measurements.")

    section("8. RECOMMENDED STARTING CONFIGURATION")
    lines.append(f"Precision               : {preferred_precision}")
    lines.append(f"Trainer flags            : {precision_flags}")
    lines.append(f"QLoRA compute dtype      : {qlora_compute_dtype}")
    lines.append("Micro-batch             : start with 1 if the model/sequence is untested; increase after a successful probe")
    lines.append("Gradient accumulation   : use it to reach the desired effective batch without increasing peak VRAM")
    lines.append("Gradient checkpointing  : enable for long sequences or limited VRAM")
    lines.append("Model use_cache         : set False during training")
    lines.append(f"DataLoader workers      : start around {suggested_workers}")
    lines.append("Checkpoint retention    : use save_total_limit=1 or 2 on limited storage")
    if expected_method == "qlora":
        lines.append("QLoRA loading           : 4-bit NF4 + double quantization is a strong default")
    lines.append(
        "Important: these are safe starting points, not automatically optimal hyperparameters."
    )

    section("9. NEXT ACTIONS - IN ORDER")
    default_actions = [
        "Verify the detected training method and trainable-parameter percentage.",
        "Run a real 2-3 step training probe using a representative longest batch.",
        "Confirm at least 1-2 GiB of safe VRAM headroom after the peak.",
        "Test evaluation, generation, and checkpoint saving separately.",
        "Only then start the long training run and monitor both allocated and reserved VRAM.",
    ]
    ordered_actions: list[str] = []
    for item in actions + default_actions:
        _add_unique(ordered_actions, item)
    for index, item in enumerate(ordered_actions, start=1):
        lines.append(f"{index}. {item}")

    section("10. FINAL DECISION")
    lines.append(f"Decision   : {status}")
    lines.append(f"Confidence : {confidence}")
    lines.append(f"Reason     : {primary_message}")
    if status == "READY TO TRAIN":
        lines.append("Proceed with a short monitored run before committing to the full training schedule.")
    elif status == "PRELIMINARY FIT - RUN PROBE":
        lines.append("Do not treat this as final approval; runtime activation memory has not been measured.")
    elif status == "NOT READY":
        lines.append("Resolve the critical findings before training.")

    return "\n".join(lines)


def print_training_resource_report(
    report: dict[str, Any],
    *,
    title: str = "LLM Training Readiness Report",
    minimum_vram_headroom_gib: float = 1.0,
    save_text_path: Optional[str | Path] = None,
) -> None:
    """Print and optionally save the English decision report.

    This function intentionally returns ``None`` so Colab does not display a
    second escaped copy containing literal ``\\n`` characters.
    """
    text = build_training_readiness_report(
        report,
        title=title,
        minimum_vram_headroom_gib=minimum_vram_headroom_gib,
    )
    print(text)

    if save_text_path:
        output = Path(save_text_path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"\nText report saved to: {output}")


def run_training_readiness_analysis(
    *,
    title: str = "LLM Training Readiness Report",
    save_text_path: Optional[str | Path] = "training_readiness_report.txt",
    minimum_vram_headroom_gib: float = 1.0,
    **inspection_kwargs: Any,
) -> dict[str, Any]:
    """One-call convenience wrapper: inspect, print, save, and return raw data."""
    report = inspect_training_resources(**inspection_kwargs)
    print_training_resource_report(
        report,
        title=title,
        minimum_vram_headroom_gib=minimum_vram_headroom_gib,
        save_text_path=save_text_path,
    )
    return report

# =============================================================================
# Version 3: staged analysis and worst-case long-run VRAM verification
# =============================================================================

_inspect_training_resources_v2 = inspect_training_resources
_build_training_readiness_report_v2 = build_training_readiness_report
_print_training_resource_report_v2 = print_training_resource_report


def _normalize_stage(stage: str, model: Any, training_step_fn: Any, batch: Any) -> str:
    normalized = str(stage or "auto").strip().lower().replace("-", "_")
    aliases = {
        "before_model": "pre_model",
        "before": "pre_model",
        "pre": "pre_model",
        "after_model": "post_model",
        "after": "post_model",
        "post": "post_model",
        "test": "training_test",
        "probe": "training_test",
        "training": "training_test",
    }
    normalized = aliases.get(normalized, normalized)
    allowed = {"auto", "pre_model", "post_model", "training_test"}
    if normalized not in allowed:
        raise ValueError(f"stage must be one of {sorted(allowed)}")
    if normalized == "auto":
        if training_step_fn is not None or batch is not None:
            return "training_test"
        if model is not None:
            return "post_model"
        return "pre_model"
    return normalized


def _model_input_device(model: Any) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except Exception as exc:
        raise RuntimeError("Could not determine the model input device.") from exc


def _model_vocab_size(model: Any) -> int:
    try:
        embeddings = model.get_input_embeddings()
        size = int(getattr(embeddings, "num_embeddings"))
        if size > 1:
            return size
    except Exception:
        pass
    config = getattr(model, "config", None)
    size = int(getattr(config, "vocab_size", 0) or 0)
    if size <= 1:
        raise RuntimeError("Could not determine a valid model vocabulary size.")
    return size


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def _create_worst_case_batch(
    model: Any,
    batch_size: int,
    sequence_length: int,
    *,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Create a full-token batch that stresses the requested shape.

    This batch contains no padding. It is intended for a memory probe only and
    is not a quality or correctness test of the dataset.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2.")

    if device is None:
        device = _model_input_device(model)
    vocab_size = _model_vocab_size(model)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(int(batch_size), int(sequence_length)),
        dtype=torch.long,
        generator=generator,
    ).to(device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    labels = input_ids.clone()
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _validate_probe_batch(
    batch: Optional[dict[str, Any]],
    planned_batch_size: Optional[int],
    planned_sequence_length: Optional[int],
    *,
    source: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "available": False,
        "source": source,
        "actual_batch_size": None,
        "actual_sequence_length": None,
        "real_tokens_per_example": None,
        "minimum_real_tokens": None,
        "maximum_real_tokens": None,
        "planned_batch_size": planned_batch_size,
        "planned_sequence_length": planned_sequence_length,
        "batch_size_verified": False,
        "sequence_length_verified": False,
        "full_token_worst_case_verified": False,
        "notes": [],
    }
    if not batch or "input_ids" not in batch or not torch.is_tensor(batch["input_ids"]):
        result["notes"].append("No tensor batch with input_ids was available for validation.")
        return result

    input_ids = batch["input_ids"]
    if input_ids.ndim != 2:
        result["notes"].append(f"input_ids must be rank 2, but shape is {tuple(input_ids.shape)}.")
        return result

    actual_batch, actual_length = map(int, input_ids.shape)
    attention_mask = batch.get("attention_mask")
    if torch.is_tensor(attention_mask) and attention_mask.shape == input_ids.shape:
        real_tokens = attention_mask.detach().to("cpu").sum(dim=1).tolist()
        real_tokens = [int(value) for value in real_tokens]
    else:
        real_tokens = [actual_length] * actual_batch

    result.update(
        {
            "available": True,
            "actual_batch_size": actual_batch,
            "actual_sequence_length": actual_length,
            "real_tokens_per_example": real_tokens,
            "minimum_real_tokens": min(real_tokens) if real_tokens else 0,
            "maximum_real_tokens": max(real_tokens) if real_tokens else 0,
        }
    )

    result["batch_size_verified"] = (
        planned_batch_size is not None and actual_batch >= int(planned_batch_size)
    )
    result["sequence_length_verified"] = (
        planned_sequence_length is not None and actual_length >= int(planned_sequence_length)
    )
    result["full_token_worst_case_verified"] = bool(
        result["batch_size_verified"]
        and result["sequence_length_verified"]
        and result["minimum_real_tokens"] >= int(planned_sequence_length or actual_length)
    )

    if planned_batch_size is not None and actual_batch < int(planned_batch_size):
        result["notes"].append(
            f"Probe batch size {actual_batch} is smaller than planned {planned_batch_size}."
        )
    if planned_sequence_length is not None and actual_length < int(planned_sequence_length):
        result["notes"].append(
            f"Probe sequence length {actual_length} is smaller than planned {planned_sequence_length}."
        )
    if result["sequence_length_verified"] and not result["full_token_worst_case_verified"]:
        result["notes"].append(
            "The tensor width reaches the planned length, but padding means not every example contains full real tokens."
        )
    return result


def _create_optimizer_for_probe(
    model: Any,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
) -> tuple[Any, str]:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters were found; apply LoRA/QLoRA first.")

    normalized = str(optimizer_name or "adamw").lower().replace("-", "_")
    if "paged" in normalized or "8bit" in normalized or "8_bit" in normalized:
        try:
            import bitsandbytes as bnb

            optimizer = bnb.optim.PagedAdamW8bit(
                trainable,
                lr=float(learning_rate),
                weight_decay=float(weight_decay),
            )
            return optimizer, "bitsandbytes.PagedAdamW8bit"
        except Exception as exc:
            fallback = torch.optim.AdamW(
                trainable,
                lr=float(learning_rate),
                weight_decay=float(weight_decay),
            )
            return fallback, f"torch.optim.AdamW fallback ({type(exc).__name__})"

    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )
    return optimizer, "torch.optim.AdamW"


def _make_default_training_step(
    model: Any,
    optimizer: Any,
    batch: dict[str, Any],
) -> Callable[[], float]:
    accepted = {"input_ids", "attention_mask", "labels", "position_ids", "token_type_ids"}

    def step() -> float:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        model_inputs = {key: value for key, value in batch.items() if key in accepted}
        outputs = model(**model_inputs)
        loss = outputs.loss
        if not torch.isfinite(loss.detach()).all():
            raise FloatingPointError(f"Non-finite loss detected: {loss.detach().float().cpu().item()}")
        loss.backward()
        optimizer.step()
        return float(loss.detach().float().cpu())

    return step


def _memory_drift_from_trace(trace: list[dict[str, Any]]) -> dict[str, Any]:
    if len(trace) < 2:
        return {
            "available": False,
            "drift_gib": None,
            "monotonic_growth": None,
            "note": "At least two completed probe steps are required for a memory-drift check.",
        }

    per_gpu: dict[int, list[float]] = {}
    for step in trace:
        for device in step.get("devices", []):
            per_gpu.setdefault(int(device["gpu_index"]), []).append(
                float(device["reserved_gib"])
            )

    details = []
    worst_drift = 0.0
    any_monotonic = False
    for gpu_index, values in sorted(per_gpu.items()):
        # Ignore the first value when possible because optimizer states can be
        # initialized lazily on the first optimizer step.
        stable_values = values[1:] if len(values) >= 3 else values
        drift = max(stable_values) - min(stable_values) if stable_values else 0.0
        monotonic = all(
            stable_values[index + 1] >= stable_values[index] - 1e-6
            for index in range(len(stable_values) - 1)
        ) and len(stable_values) >= 2
        worst_drift = max(worst_drift, drift)
        any_monotonic = any_monotonic or monotonic
        details.append(
            {
                "gpu_index": gpu_index,
                "reserved_by_step_gib": values,
                "post_initialization_drift_gib": round(drift, 3),
                "monotonic_non_decreasing": monotonic,
            }
        )

    return {
        "available": True,
        "drift_gib": round(worst_drift, 3),
        "monotonic_growth": any_monotonic,
        "devices": details,
        "note": "Small allocator changes are normal; sustained growth can indicate a leak or retained tensors.",
    }


def _dataset_plan_summary(
    dataset_num_examples: Optional[int],
    num_train_epochs: Optional[float],
    effective_batch_size: Optional[int],
    average_probe_step_seconds: Optional[float] = None,
) -> dict[str, Any]:
    import math

    result = {
        "dataset_num_examples": dataset_num_examples,
        "num_train_epochs": num_train_epochs,
        "effective_batch_size": effective_batch_size,
        "optimizer_steps_per_epoch": None,
        "estimated_total_optimizer_steps": None,
        "average_probe_step_seconds": average_probe_step_seconds,
        "estimated_training_hours": None,
        "time_estimate_note": "A probe-step timing is only a rough estimate; evaluation, saving, logging, and data loading add overhead.",
        "vram_note": (
            "Total dataset size changes training duration and total steps, not peak VRAM, "
            "provided batch size and sequence length remain bounded."
        ),
    }
    if (
        dataset_num_examples is not None
        and num_train_epochs is not None
        and effective_batch_size is not None
        and effective_batch_size > 0
    ):
        steps_per_epoch = math.ceil(int(dataset_num_examples) / int(effective_batch_size))
        result["optimizer_steps_per_epoch"] = steps_per_epoch
        result["estimated_total_optimizer_steps"] = math.ceil(
            steps_per_epoch * float(num_train_epochs)
        )
        if average_probe_step_seconds is not None:
            result["estimated_training_hours"] = round(
                result["estimated_total_optimizer_steps"]
                * float(average_probe_step_seconds)
                / 3600.0,
                3,
            )
    return result


def inspect_training_resources(
    *,
    stage: str = "auto",
    model: Any = None,
    optimizer: Any = None,
    batch: Optional[dict[str, Any]] = None,
    training_step_fn: Optional[Callable[[], Any]] = None,
    auto_create_optimizer: bool = True,
    auto_create_worst_case_batch: bool = True,
    optimizer_name: str = "adamw",
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    per_device_batch_size: Optional[int] = None,
    sequence_length: Optional[int] = None,
    probe_steps: Optional[int] = None,
    dataset_num_examples: Optional[int] = None,
    num_train_epochs: Optional[float] = None,
    minimum_vram_headroom_gib: float = 1.5,
    allowed_memory_drift_gib: float = 0.25,
    require_full_length_worst_case: bool = True,
    auto_disable_use_cache: bool = True,
    auto_enable_gradient_checkpointing: bool = True,
    restore_trainable_parameters_after_probe: bool = True,
    maximum_snapshot_gib: float = 1.0,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run one of three stages: pre_model, post_model, or training_test.

    pre_model:
        Hardware and user-supplied model estimates only.
    post_model:
        Inspect the loaded model, quantization, PEFT, and trainable parameters.
    training_test:
        Execute repeated training steps. If no batch is supplied, a synthetic
        full-token worst-case batch is created from per_device_batch_size and
        sequence_length. If no optimizer is supplied, one is created for the probe.

    The long-run verdict covers CUDA-memory risk for the tested configuration.
    It cannot guarantee against Colab disconnection, power/network failure,
    corrupted samples, disk exhaustion, or unrelated software errors.
    """
    resolved_stage = _normalize_stage(stage, model, training_step_fn, batch)

    if resolved_stage == "pre_model" and model is not None:
        raise ValueError("stage='pre_model' must be used without a loaded model.")
    if resolved_stage in {"post_model", "training_test"} and model is None:
        raise ValueError(f"stage='{resolved_stage}' requires model=...")
    if resolved_stage == "training_test":
        if per_device_batch_size is None or sequence_length is None:
            raise ValueError(
                "training_test requires per_device_batch_size and sequence_length."
            )
        if int(per_device_batch_size) < 1 or int(sequence_length) < 2:
            raise ValueError("Batch size must be >= 1 and sequence_length must be >= 2.")

    if probe_steps is None:
        probe_steps = 5 if resolved_stage == "training_test" else 2
    probe_steps = int(probe_steps)
    if resolved_stage == "training_test" and probe_steps < 3:
        raise ValueError("Use probe_steps >= 3 for a meaningful long-run memory check.")

    probe_batch = batch
    batch_source = "user supplied" if batch is not None else "not supplied"
    created_optimizer_name = None
    created_optimizer = optimizer
    memory_trace: list[dict[str, Any]] = []
    automatic_changes: list[str] = []
    trainable_snapshot: Optional[dict[str, torch.Tensor]] = None
    snapshot_note: Optional[str] = None

    if resolved_stage == "training_test":
        config = getattr(model, "config", None)
        max_positions = int(
            getattr(config, "max_position_embeddings", 0)
            or getattr(config, "n_positions", 0)
            or 0
        )
        if max_positions and int(sequence_length) > max_positions:
            raise ValueError(
                f"sequence_length={sequence_length} exceeds model maximum {max_positions}."
            )

        if auto_disable_use_cache and config is not None and getattr(config, "use_cache", None) is True:
            config.use_cache = False
            automatic_changes.append("Set model.config.use_cache=False for the training probe and future training.")

        if auto_enable_gradient_checkpointing and kwargs.get("gradient_checkpointing") is True:
            if hasattr(model, "gradient_checkpointing_enable"):
                try:
                    model.gradient_checkpointing_enable()
                    automatic_changes.append("Enabled model gradient checkpointing.")
                except Exception as exc:
                    automatic_changes.append(
                        f"Could not enable gradient checkpointing automatically: {type(exc).__name__}."
                    )

        if restore_trainable_parameters_after_probe:
            trainable_storage = sum(
                int(parameter.numel()) * int(parameter.element_size())
                for parameter in model.parameters()
                if parameter.requires_grad
            )
            trainable_storage_gib = trainable_storage / GIB
            if trainable_storage_gib <= float(maximum_snapshot_gib):
                trainable_snapshot = {
                    name: parameter.detach().to("cpu").clone()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                }
                snapshot_note = (
                    f"Snapshotted {trainable_storage_gib:.3f} GiB of trainable parameters and restored them after the probe."
                )
            else:
                snapshot_note = (
                    f"Trainable parameters require {trainable_storage_gib:.3f} GiB, above maximum_snapshot_gib={maximum_snapshot_gib:.3f}; weights were not snapshotted."
                )

    if resolved_stage == "training_test" and training_step_fn is None:
        if probe_batch is None:
            if not auto_create_worst_case_batch:
                raise ValueError(
                    "Provide batch=..., training_step_fn=..., or set auto_create_worst_case_batch=True."
                )
            probe_batch = _create_worst_case_batch(
                model,
                int(per_device_batch_size),
                int(sequence_length),
            )
            batch_source = "synthetic full-token worst-case batch"
        else:
            probe_batch = _move_batch_to_device(probe_batch, _model_input_device(model))

        if "labels" not in probe_batch and "input_ids" in probe_batch:
            probe_batch["labels"] = probe_batch["input_ids"].clone()

        if created_optimizer is None:
            if not auto_create_optimizer:
                raise ValueError(
                    "Provide optimizer=... or set auto_create_optimizer=True."
                )
            created_optimizer, created_optimizer_name = _create_optimizer_for_probe(
                model,
                optimizer_name,
                learning_rate,
                weight_decay,
            )
        else:
            created_optimizer_name = type(created_optimizer).__name__

        training_step_fn = _make_default_training_step(
            model,
            created_optimizer,
            probe_batch,
        )

    batch_validation = _validate_probe_batch(
        probe_batch,
        per_device_batch_size,
        sequence_length,
        source=batch_source,
    )

    traced_training_step_fn = training_step_fn
    if resolved_stage == "training_test" and training_step_fn is not None:
        original_step_fn = training_step_fn

        def traced_training_step_fn() -> Any:
            step_start = time.perf_counter()
            value = original_step_fn()
            step_seconds = time.perf_counter() - step_start
            if torch.cuda.is_available():
                devices = []
                for index in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(index)
                    devices.append(
                        {
                            "gpu_index": index,
                            "allocated_gib": _safe_float(
                                _gib(torch.cuda.memory_allocated(index))
                            ),
                            "reserved_gib": _safe_float(
                                _gib(torch.cuda.memory_reserved(index))
                            ),
                        }
                    )
                memory_trace.append(
                    {
                        "step": len(memory_trace) + 1,
                        "devices": devices,
                        "returned_value": float(value) if isinstance(value, (int, float)) else None,
                        "duration_seconds": round(step_seconds, 4),
                    }
                )
            return value

    legacy_kwargs = dict(kwargs)
    legacy_kwargs.update(
        {
            "model": model,
            "optimizer_name": optimizer_name,
            "per_device_batch_size": per_device_batch_size,
            "sequence_length": sequence_length,
            "training_step_fn": (
                traced_training_step_fn if resolved_stage == "training_test" else None
            ),
            "probe_steps": probe_steps,
        }
    )

    report = _inspect_training_resources_v2(**legacy_kwargs)

    if trainable_snapshot is not None and model is not None:
        named_parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, saved_value in trainable_snapshot.items():
                parameter = named_parameters.get(name)
                if parameter is not None:
                    parameter.copy_(saved_value.to(parameter.device, dtype=parameter.dtype))
        automatic_changes.append("Restored trainable model parameters after the synthetic/probe optimizer steps.")

    plan = report.get("training_plan", {}) or {}
    step_durations = [
        float(item["duration_seconds"])
        for item in memory_trace
        if item.get("duration_seconds") is not None
    ]
    average_probe_step_seconds = (
        sum(step_durations[1:] if len(step_durations) > 1 else step_durations)
        / len(step_durations[1:] if len(step_durations) > 1 else step_durations)
        if step_durations
        else None
    )
    dataset_plan = _dataset_plan_summary(
        dataset_num_examples,
        num_train_epochs,
        plan.get("effective_batch_size"),
        average_probe_step_seconds=average_probe_step_seconds,
    )
    memory_drift = _memory_drift_from_trace(memory_trace)

    report["report_version"] = "3.0"
    report["analysis_stage"] = resolved_stage
    report["batch_validation"] = batch_validation
    report["dataset_plan"] = dataset_plan
    report["probe_memory_trace"] = memory_trace
    report["probe_memory_drift"] = memory_drift
    report["probe_safety"] = {
        "automatic_changes": automatic_changes,
        "trainable_snapshot_note": snapshot_note,
        "weights_restored_after_probe": trainable_snapshot is not None,
        "warning_for_user_supplied_optimizer": (
            "A user-supplied optimizer may have modified internal optimizer state during the probe."
            if optimizer is not None and resolved_stage == "training_test"
            else None
        ),
    }
    report["probe_optimizer"] = {
        "requested_name": optimizer_name,
        "actual_probe_optimizer": created_optimizer_name,
        "auto_created": optimizer is None and created_optimizer is not None,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
    }
    report["continuity_policy"] = {
        "minimum_vram_headroom_gib": float(minimum_vram_headroom_gib),
        "allowed_memory_drift_gib": float(allowed_memory_drift_gib),
        "require_full_length_worst_case": bool(require_full_length_worst_case),
        "minimum_probe_steps": 3,
    }

    probe = report.get("cuda_peak_probe")
    devices = (report.get("gpu", {}) or {}).get("devices", []) or []
    device_by_index = {device.get("index"): device for device in devices}
    lowest_headroom = None
    if probe and probe.get("ok"):
        values = []
        for peak in probe.get("devices", []) or []:
            safe_limit = _safe_float(
                device_by_index.get(peak.get("gpu_index"), {}).get("safe_vram_limit_gib")
            )
            peak_reserved = _safe_float(peak.get("peak_reserved_gib"))
            values.append(safe_limit - peak_reserved)
        if values:
            lowest_headroom = min(values)

    use_cache = None
    if report.get("model"):
        use_cache = report["model"].get("use_cache")

    reasons: list[str] = []
    limitations = [
        "This verdict covers CUDA-memory risk for the tested model, batch size, and sequence length.",
        "It cannot guarantee against Colab/session interruption, disk exhaustion, bad samples, NaN loss, network failure, or unrelated software errors.",
    ]

    if resolved_stage == "pre_model":
        continuity_status = "NOT TESTED - PRE-MODEL ESTIMATE"
        confidence = "Low"
        reasons.append("No loaded model or real training step was tested.")
    elif resolved_stage == "post_model":
        continuity_status = "NOT TESTED - MODEL SETUP ONLY"
        confidence = "Medium"
        reasons.append("The loaded model was inspected, but runtime activation memory was not tested.")
    elif not probe or not probe.get("ok"):
        continuity_status = "HIGH RISK / NOT VERIFIED"
        confidence = "High"
        reasons.append("The real training probe did not complete successfully.")
    else:
        worst_case_ok = bool(batch_validation.get("full_token_worst_case_verified"))
        headroom_ok = (
            lowest_headroom is not None
            and lowest_headroom >= float(minimum_vram_headroom_gib)
        )
        drift_value = memory_drift.get("drift_gib")
        drift_ok = (
            memory_drift.get("available")
            and drift_value is not None
            and float(drift_value) <= float(allowed_memory_drift_gib)
        )
        cache_ok = use_cache is not True
        steps_ok = int(probe.get("completed_steps", 0)) >= 3

        if not worst_case_ok and require_full_length_worst_case:
            reasons.append("The tested batch was not verified as a full-token worst-case batch.")
        if not headroom_ok:
            reasons.append(
                f"Safe VRAM headroom is below {minimum_vram_headroom_gib:.2f} GiB or could not be measured."
            )
        if not drift_ok:
            reasons.append(
                f"Post-initialization reserved-memory drift exceeds {allowed_memory_drift_gib:.2f} GiB or was not measurable."
            )
        if not cache_ok:
            reasons.append("model.config.use_cache is still True.")
        if not steps_ok:
            reasons.append("Fewer than three training steps completed.")

        strict_pass = (
            (worst_case_ok or not require_full_length_worst_case)
            and headroom_ok
            and drift_ok
            and cache_ok
            and steps_ok
        )
        if strict_pass:
            continuity_status = "LOW CUDA-OOM RISK FOR THE FULL RUN"
            confidence = "High"
            reasons.append(
                "A full-token worst-case batch completed repeated steps within the safe VRAM budget without material memory growth."
            )
        elif headroom_ok and steps_ok:
            continuity_status = "SHORT RUN PASSED - LONG RUN CONDITIONAL"
            confidence = "Medium"
            if not reasons:
                reasons.append("The probe passed, but not every strict long-run condition was verified.")
        else:
            continuity_status = "HIGH CUDA-OOM RISK / CHANGES REQUIRED"
            confidence = "High"

    report["long_run_continuity"] = {
        "status": continuity_status,
        "confidence": confidence,
        "lowest_safe_headroom_gib": (
            round(lowest_headroom, 3) if lowest_headroom is not None else None
        ),
        "reasons": reasons,
        "limitations": limitations,
        "covers_mid_run_cuda_oom": continuity_status.startswith("LOW CUDA-OOM RISK"),
    }

    save_json_path = legacy_kwargs.get("save_json_path")
    if save_json_path:
        output = Path(save_json_path).expanduser().resolve()
        output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        report["saved_json_path"] = str(output)

    return report


def _replace_report_header_and_decision(
    base_text: str,
    status: str,
    confidence: str,
    reason: str,
) -> str:
    import re

    text = re.sub(r"(?m)^Status\s+:.*$", f"Status         : {status}", base_text, count=1)
    text = re.sub(r"(?m)^Confidence\s+:.*$", f"Confidence     : {confidence}", text, count=1)
    text = re.sub(r"(?m)^Main conclusion:.*$", f"Main conclusion: {reason}", text, count=1)

    final_pattern = (
        r"(?ms)(={88}\n10\. FINAL DECISION\n={88}\n)"
        r"Decision\s+:.*?"
        r"(?=\Z)"
    )
    replacement = (
        r"\1"
        f"Decision   : {status}\n"
        f"Confidence : {confidence}\n"
        f"Reason     : {reason}\n"
        "Scope      : This decision addresses CUDA-memory stability for the tested configuration only.\n"
        "Reminder   : Save checkpoints because external runtime or data errors can still interrupt training."
    )
    return re.sub(final_pattern, replacement, text)


def build_training_readiness_report(
    report: dict[str, Any],
    *,
    title: str = "LLM Training Readiness Report",
    minimum_vram_headroom_gib: float = 1.5,
) -> str:
    """Build the original report plus staged and long-run continuity sections."""
    base = _build_training_readiness_report_v2(
        report,
        title=title,
        minimum_vram_headroom_gib=minimum_vram_headroom_gib,
    )

    continuity = report.get("long_run_continuity", {}) or {}
    status = continuity.get("status", "NOT VERIFIED")
    confidence = continuity.get("confidence", "Low")
    reasons = continuity.get("reasons", []) or []
    reason = reasons[0] if reasons else "No continuity conclusion was available."
    base = _replace_report_header_and_decision(base, status, confidence, reason)

    validation = report.get("batch_validation", {}) or {}
    dataset_plan = report.get("dataset_plan", {}) or {}
    drift = report.get("probe_memory_drift", {}) or {}
    policy = report.get("continuity_policy", {}) or {}
    stage = report.get("analysis_stage", "unknown")

    section_lines = [
        "",
        "=" * 88,
        "6B. LONG-RUN VRAM CONTINUITY CHECK",
        "=" * 88,
        f"Analysis stage              : {stage}",
        f"Continuity verdict          : {status}",
        f"Confidence                  : {confidence}",
        f"Probe batch source          : {validation.get('source', 'N/A')}",
        f"Actual probe shape          : {validation.get('actual_batch_size', 'N/A')} x {validation.get('actual_sequence_length', 'N/A')}",
        f"Planned probe shape         : {validation.get('planned_batch_size', 'N/A')} x {validation.get('planned_sequence_length', 'N/A')}",
        f"Full-token worst case       : {validation.get('full_token_worst_case_verified', False)}",
        f"Real tokens per example     : {validation.get('real_tokens_per_example', 'N/A')}",
        f"Lowest safe VRAM headroom   : {_format_gib(continuity.get('lowest_safe_headroom_gib'))}",
        f"Allowed memory drift        : {policy.get('allowed_memory_drift_gib', 'N/A')} GiB",
        f"Measured memory drift       : {_format_gib(drift.get('drift_gib'))}",
        f"Probe steps                 : {(report.get('cuda_peak_probe') or {}).get('completed_steps', 0)}",
        f"Probe weights restored      : {(report.get('probe_safety') or {}).get('weights_restored_after_probe', False)}",
        f"Probe safety note           : {(report.get('probe_safety') or {}).get('trainable_snapshot_note', 'N/A')}",
        "",
        "Reasons:",
    ]
    for item in reasons:
        section_lines.append(f"  - {item}")
    for item in validation.get("notes", []) or []:
        section_lines.append(f"  - Batch note: {item}")

    section_lines.extend(
        [
            "",
            "What this confirms:",
            "  - If the verdict is LOW CUDA-OOM RISK, batches bounded by the tested batch size",
            "    and sequence length are unlikely to cause a mid-run CUDA out-of-memory failure.",
            "  - Total dataset example count affects duration and optimizer steps, not peak VRAM.",
            "",
            "What this cannot guarantee:",
        ]
    )
    for item in continuity.get("limitations", []) or []:
        section_lines.append(f"  - {item}")

    section_lines.extend(
        [
            "",
            "Dataset/training duration plan:",
            f"  Dataset examples           : {dataset_plan.get('dataset_num_examples', 'Not supplied')}",
            f"  Epochs                     : {dataset_plan.get('num_train_epochs', 'Not supplied')}",
            f"  Optimizer steps / epoch    : {dataset_plan.get('optimizer_steps_per_epoch', 'N/A')}",
            f"  Estimated total steps      : {dataset_plan.get('estimated_total_optimizer_steps', 'N/A')}",
            f"  Average probe step time    : {dataset_plan.get('average_probe_step_seconds', 'N/A')} seconds",
            f"  Rough training time        : {dataset_plan.get('estimated_training_hours', 'N/A')} hours",
            f"  Time estimate note         : {dataset_plan.get('time_estimate_note')}",
            f"  VRAM rule                  : {dataset_plan.get('vram_note')}",
        ]
    )

    marker = "\n" + "=" * 88 + "\n7. RISKS AND FINDINGS"
    insertion = "\n".join(section_lines)
    if marker in base:
        base = base.replace(marker, insertion + marker, 1)
    else:
        base = base + "\n" + insertion
    return base


def print_training_resource_report(
    report: dict[str, Any],
    *,
    title: str = "LLM Training Readiness Report",
    minimum_vram_headroom_gib: float = 1.5,
    save_text_path: Optional[str | Path] = None,
) -> None:
    text = build_training_readiness_report(
        report,
        title=title,
        minimum_vram_headroom_gib=minimum_vram_headroom_gib,
    )
    print(text)
    if save_text_path:
        output = Path(save_text_path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"\nText report saved to: {output}")


def run_training_readiness_analysis(
    *,
    stage: str = "auto",
    title: str = "LLM Training Readiness Report",
    save_text_path: Optional[str | Path] = "training_readiness_report.txt",
    minimum_vram_headroom_gib: float = 1.5,
    **inspection_kwargs: Any,
) -> dict[str, Any]:
    """Inspect, print, save, and return the staged readiness report."""
    report = inspect_training_resources(
        stage=stage,
        minimum_vram_headroom_gib=minimum_vram_headroom_gib,
        **inspection_kwargs,
    )
    print_training_resource_report(
        report,
        title=title,
        minimum_vram_headroom_gib=minimum_vram_headroom_gib,
        save_text_path=save_text_path,
    )
    return report


# =============================================================================
# Public class-based API
# =============================================================================


class ModelTokenizerReporter:
    """Create hardware, model, fine-tuning, memory, and tokenizer reports."""

    # Existing readiness-engine operations exposed through one organized class.
    inspect_training_resources = staticmethod(inspect_training_resources)
    build_training_readiness_report = staticmethod(build_training_readiness_report)
    print_training_resource_report = staticmethod(print_training_resource_report)
    run_training_readiness_analysis = staticmethod(run_training_readiness_analysis)

    # Useful model-level inspection methods from the internal engine.
    inspect_loaded_model = staticmethod(_inspect_loaded_model)
    detect_quantization = staticmethod(_detect_quantization)
    detect_peft = staticmethod(_detect_peft)

    @staticmethod
    def _make_json_safe(value: Any) -> Any:
        """Convert tokenizer metadata to JSON-safe Python values."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {
                str(key): ModelTokenizerReporter._make_json_safe(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [
                ModelTokenizerReporter._make_json_safe(item)
                for item in value
            ]
        return str(value)

    @staticmethod
    def _reasonable_tokenizer_limit(value: Any) -> Optional[int]:
        """Return a practical tokenizer limit or None when it is unspecified."""
        try:
            limit = int(value)
        except (TypeError, ValueError, OverflowError):
            return None

        # Hugging Face sometimes uses a huge integer to mean "not specified".
        if limit <= 0 or limit >= 10_000_000:
            return None
        return limit

    @staticmethod
    def _model_context_length(model: Any) -> tuple[Optional[int], Optional[str]]:
        """Find the most relevant context-length field in the model config."""
        if model is None:
            return None, None

        config = getattr(model, "config", None)
        if config is None:
            return None, None

        for field in (
            "max_position_embeddings",
            "n_positions",
            "max_sequence_length",
            "seq_length",
            "model_max_length",
        ):
            value = getattr(config, field, None)
            try:
                value = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if value > 0:
                return value, field
        return None, None

    @classmethod
    def inspect_tokenizer(
        cls,
        tokenizer: Any,
        *,
        model: Any = None,
        sample_text: Optional[str] = None,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        """Inspect tokenizer size, limits, special tokens, and chat template."""
        if tokenizer is None:
            raise ValueError("tokenizer must not be None.")

        try:
            tokenizer_size = int(len(tokenizer))
        except Exception:
            tokenizer_size = None

        try:
            base_vocab_size = int(getattr(tokenizer, "vocab_size"))
        except (TypeError, ValueError, AttributeError):
            base_vocab_size = None

        try:
            added_vocabulary_size = len(tokenizer.get_added_vocab())
        except Exception:
            added_vocabulary_size = None

        raw_tokenizer_limit = getattr(tokenizer, "model_max_length", None)
        tokenizer_limit = cls._reasonable_tokenizer_limit(raw_tokenizer_limit)
        model_context, model_context_field = cls._model_context_length(model)

        available_limits = [
            limit for limit in (tokenizer_limit, model_context) if limit is not None
        ]
        effective_safe_limit = min(available_limits) if available_limits else None

        special_tokens = {}
        for name in (
            "bos_token",
            "eos_token",
            "pad_token",
            "unk_token",
            "sep_token",
            "cls_token",
            "mask_token",
        ):
            special_tokens[name] = {
                "token": cls._make_json_safe(getattr(tokenizer, name, None)),
                "id": cls._make_json_safe(getattr(tokenizer, f"{name}_id", None)),
            }

        chat_template = getattr(tokenizer, "chat_template", None)
        sample_analysis = None
        if sample_text is not None:
            encoded = tokenizer.encode(
                str(sample_text),
                add_special_tokens=add_special_tokens,
            )
            sample_analysis = {
                "text": str(sample_text),
                "add_special_tokens": bool(add_special_tokens),
                "token_count": len(encoded),
                "first_token_ids": [int(item) for item in encoded[:30]],
            }

        return {
            "tokenizer_class": type(tokenizer).__name__,
            "name_or_path": getattr(tokenizer, "name_or_path", None),
            "tokenizer_size": tokenizer_size,
            "base_vocab_size": base_vocab_size,
            "added_vocabulary_size": added_vocabulary_size,
            "raw_model_max_length": cls._make_json_safe(raw_tokenizer_limit),
            "tokenizer_max_length": tokenizer_limit,
            "tokenizer_limit_is_unspecified": tokenizer_limit is None,
            "model_context_length": model_context,
            "model_context_source": model_context_field,
            "effective_safe_length": effective_safe_limit,
            "padding_side": getattr(tokenizer, "padding_side", None),
            "truncation_side": getattr(tokenizer, "truncation_side", None),
            "special_tokens_map": cls._make_json_safe(
                getattr(tokenizer, "special_tokens_map", {})
            ),
            "special_tokens": special_tokens,
            "chat_template_available": bool(chat_template),
            "chat_template_preview": (
                str(chat_template)[:1000] if chat_template else None
            ),
            "sample_analysis": sample_analysis,
            "important_note": (
                "The model context length is the architectural ceiling. "
                "tokenizer.model_max_length is tokenizer metadata and may be "
                "different or effectively unspecified."
            ),
        }

    @staticmethod
    def build_tokenizer_report(
        report: dict[str, Any],
        *,
        title: str = "Tokenizer Inspection Report",
    ) -> str:
        """Convert tokenizer metadata into a readable English report."""
        special = report.get("special_tokens", {}) or {}

        lines = [
            "=" * 76,
            title,
            "=" * 76,
            f"Tokenizer class       : {report.get('tokenizer_class', 'Unknown')}",
            f"Name or path          : {report.get('name_or_path') or 'Unknown'}",
            f"Tokenizer size        : {_format_int(report.get('tokenizer_size'))}",
            f"Base vocabulary size  : {_format_int(report.get('base_vocab_size'))}",
            f"Added vocabulary size : {_format_int(report.get('added_vocabulary_size'))}",
            "",
            f"Model context length  : {report.get('model_context_length') or 'Unknown'}",
            f"Context config field  : {report.get('model_context_source') or 'Unknown'}",
            f"Tokenizer max length  : {report.get('tokenizer_max_length') or 'Unspecified'}",
            f"Effective safe length : {report.get('effective_safe_length') or 'Unknown'}",
            "",
            f"Padding side          : {report.get('padding_side', 'Unknown')}",
            f"Truncation side       : {report.get('truncation_side', 'Unknown')}",
            f"Chat template         : {report.get('chat_template_available', False)}",
            "",
            "SPECIAL TOKENS",
            "-" * 76,
        ]

        for token_name in (
            "bos_token",
            "eos_token",
            "pad_token",
            "unk_token",
            "sep_token",
            "cls_token",
            "mask_token",
        ):
            item = special.get(token_name, {}) or {}
            lines.append(
                f"{token_name:<12}: token={item.get('token')!r} | id={item.get('id')}"
            )

        sample = report.get("sample_analysis")
        if sample:
            lines.extend(
                [
                    "",
                    "SAMPLE TOKENIZATION",
                    "-" * 76,
                    f"Token count           : {sample.get('token_count')}",
                    f"Added special tokens  : {sample.get('add_special_tokens')}",
                    f"First token IDs        : {sample.get('first_token_ids')}",
                ]
            )

        lines.extend(
            [
                "",
                "HOW TO INTERPRET",
                "-" * 76,
                "Use model context length as the architectural ceiling.",
                "Choose training sequence length from dataset statistics and VRAM.",
                "Verify that pad_token exists before padded batching.",
                "Use the model chat template for instruction/chat fine-tuning.",
                "",
                f"Note: {report.get('important_note', '')}",
            ]
        )
        return "\n".join(lines)

    @classmethod
    def print_tokenizer_report(
        cls,
        report: dict[str, Any],
        *,
        title: str = "Tokenizer Inspection Report",
        save_text_path: Optional[str | Path] = None,
        save_json_path: Optional[str | Path] = None,
    ) -> None:
        """Print and optionally save tokenizer text and JSON reports."""
        text = cls.build_tokenizer_report(report, title=title)
        print(text)

        if save_text_path:
            output = Path(save_text_path).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding="utf-8")
            print(f"\nTokenizer text report saved to: {output}")

        if save_json_path:
            output = Path(save_json_path).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(report, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            print(f"Tokenizer JSON report saved to: {output}")

    @classmethod
    def run_tokenizer_analysis(
        cls,
        tokenizer: Any,
        *,
        model: Any = None,
        sample_text: Optional[str] = None,
        add_special_tokens: bool = False,
        title: str = "Tokenizer Inspection Report",
        save_text_path: Optional[str | Path] = None,
        save_json_path: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Inspect, print, optionally save, and return tokenizer information."""
        report = cls.inspect_tokenizer(
            tokenizer,
            model=model,
            sample_text=sample_text,
            add_special_tokens=add_special_tokens,
        )
        cls.print_tokenizer_report(
            report,
            title=title,
            save_text_path=save_text_path,
            save_json_path=save_json_path,
        )
        return report

    @classmethod
    def run_model_tokenizer_analysis(
        cls,
        *,
        tokenizer: Any,
        model: Any = None,
        stage: str = "auto",
        readiness_title: str = "LLM Training Readiness Report",
        tokenizer_title: str = "Tokenizer Inspection Report",
        sample_text: Optional[str] = None,
        tokenizer_add_special_tokens: bool = False,
        save_combined_text_path: Optional[str | Path] = None,
        save_tokenizer_json_path: Optional[str | Path] = None,
        minimum_vram_headroom_gib: float = 1.5,
        **inspection_kwargs: Any,
    ) -> dict[str, Any]:
        """Run readiness and tokenizer reports together."""
        if model is not None:
            inspection_kwargs["model"] = model

        readiness = cls.inspect_training_resources(
            stage=stage,
            minimum_vram_headroom_gib=minimum_vram_headroom_gib,
            **inspection_kwargs,
        )
        readiness_text = cls.build_training_readiness_report(
            readiness,
            title=readiness_title,
            minimum_vram_headroom_gib=minimum_vram_headroom_gib,
        )

        tokenizer_report = cls.inspect_tokenizer(
            tokenizer,
            model=model,
            sample_text=sample_text,
            add_special_tokens=tokenizer_add_special_tokens,
        )
        tokenizer_text = cls.build_tokenizer_report(
            tokenizer_report,
            title=tokenizer_title,
        )

        combined_text = readiness_text + "\n\n" + tokenizer_text
        print(combined_text)

        if save_combined_text_path:
            output = Path(save_combined_text_path).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(combined_text, encoding="utf-8")
            print(f"\nCombined report saved to: {output}")

        if save_tokenizer_json_path:
            output = Path(save_tokenizer_json_path).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(
                    tokenizer_report,
                    indent=2,
                    ensure_ascii=False,
                    default=str,
                ),
                encoding="utf-8",
            )
            print(f"Tokenizer JSON report saved to: {output}")

        return {
            "readiness_report": readiness,
            "tokenizer_report": tokenizer_report,
            "combined_text": combined_text,
        }
    @classmethod
    def inspect_model_and_tokenizer(cls, model, tokenizer):
      num_params = sum(p.numel() for p in model.parameters())
      trainable_params = sum(
          p.numel()
          for p in model.parameters()
          if p.requires_grad
      )
      model_size = sum(
      p.numel() * p.element_size()
      for p in model.parameters()
      )

      first_param = next(model.parameters())
      config = model.config
      ################

      print("=" * 60)
      print("MODEL REPORT")
      print("=" * 60)

      print(f"Architecture        : {getattr(config, 'architectures', None)}")
      print(f"Model type           : {getattr(config, 'model_type', None)}")
      print(f"Model size            : {model_size / 1024**2:.2f} MB")
      print(f"Parameters           : {num_params:,}")
      print(f"Parameters (B)      : {num_params / 1e9:.3f}B")
      print(f"Trainable params   : {trainable_params:,}")
      print(f"Trainable percent  : {100 * trainable_params / num_params:.6f}%")

      print(f"Parameter dtype    : {first_param.dtype}")
      print(f"Bytes per element  : {first_param.element_size()}")

      print(f"Hidden size            : {getattr(config, 'hidden_size', None)}")
      print(f"Layers                    : {getattr(config, 'num_hidden_layers', None)}")
      print(f"Attention heads     : {getattr(config, 'num_attention_heads', None)}")
      print(f"KV heads                : {getattr(config, 'num_key_value_heads', None)}")
      print(f"Vocabulary size      : {getattr(config, 'vocab_size', None)}")
      print(f"Model context        : {getattr(config, 'max_position_embeddings', None)}")

      print("\n" + "=" * 60)
      print("TOKENIZER REPORT")
      print("=" * 60)

      print(f"Tokenizer class      : {tokenizer.__class__.__name__}")
      print(f"Tokenizer size        : {len(tokenizer):,}")
      print(f"Model max length   : {tokenizer.model_max_length}")

      print(f"PAD token              : {tokenizer.pad_token}")
      print(f"PAD token ID         : {tokenizer.pad_token_id}")

      print(f"EOS token              : {tokenizer.eos_token}")
      print(f"EOS token ID         : {tokenizer.eos_token_id}")

      print(f"BOS token              : {tokenizer.bos_token}")
      print(f"BOS token ID         : {tokenizer.bos_token_id}")

      print(f"UNK token              : {tokenizer.unk_token}")
      print(f"UNK token ID         : {tokenizer.unk_token_id}")

      print("\nSpecial tokens:")
      print(tokenizer.special_tokens_map)

      print("\nChat template available : ", tokenizer.chat_template is not None)
      print("=" * 60)

    @staticmethod
    def how_to_use() -> None:
        """Print examples for all model/tokenizer report stages."""
        example = r'''
from llm_training_toolkit import ModelTokenizerReporter

# 1. Before loading the model
pre_model_report = ModelTokenizerReporter.run_training_readiness_analysis(
    stage="pre_model",
    title="Pre-Model QLoRA Readiness Report",
    expected_training_method="qlora",
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    total_parameter_count=500_000_000,
    trainable_parameter_count=5_000_000,
    weight_bits=4,
    per_device_batch_size=2,
    sequence_length=512,
    gradient_accumulation_steps=4,
    optimizer_name="paged_adamw_8bit",
    gradient_checkpointing=True,
    packing=True,
    dataset_num_examples=100,
    num_train_epochs=3,
    storage_path="/content",
    run_disk_test=True,
    benchmark_gpu_links=True,
    save_json_path="/content/pre_model_report.json",
    save_text_path="/content/pre_model_report.txt",
)

# 2. After loading the model and applying LoRA/QLoRA
post_model_report = ModelTokenizerReporter.run_training_readiness_analysis(
    stage="post_model",
    title="Loaded Model QLoRA Readiness Report",
    model=model,
    expected_training_method="qlora",
    per_device_batch_size=2,
    sequence_length=512,
    gradient_accumulation_steps=4,
    optimizer_name="paged_adamw_8bit",
    gradient_checkpointing=True,
    packing=True,
    dataset_num_examples=len(formatted_dataset),
    num_train_epochs=3,
    storage_path="/content",
    run_disk_test=False,
    benchmark_gpu_links=False,
    save_json_path="/content/post_model_report.json",
    save_text_path="/content/post_model_report.txt",
)

# 3. Final training-memory test
final_report = ModelTokenizerReporter.run_training_readiness_analysis(
    stage="training_test",
    title="Final Long-Run QLoRA Readiness Report",
    model=model,
    expected_training_method="qlora",
    per_device_batch_size=2,
    sequence_length=512,
    gradient_accumulation_steps=4,
    optimizer_name="paged_adamw_8bit",
    learning_rate=2e-4,
    weight_decay=0.01,
    gradient_checkpointing=True,
    packing=True,
    dataset_num_examples=len(formatted_dataset),
    num_train_epochs=3,
    auto_create_worst_case_batch=True,
    auto_create_optimizer=True,
    probe_steps=5,
    minimum_vram_headroom_gib=1.5,
    allowed_memory_drift_gib=0.25,
    require_full_length_worst_case=True,
    auto_disable_use_cache=True,
    auto_enable_gradient_checkpointing=True,
    restore_trainable_parameters_after_probe=True,
    storage_path="/content",
    run_disk_test=False,
    benchmark_gpu_links=False,
    save_json_path="/content/final_training_report.json",
    save_text_path="/content/final_training_report.txt",
)

# 4. Tokenizer-only report
tokenizer_report = ModelTokenizerReporter.run_tokenizer_analysis(
    tokenizer=tokenizer,
    model=model,
    sample_text="Hello, how are you?",
    add_special_tokens=False,
    save_text_path="/content/tokenizer_report.txt",
    save_json_path="/content/tokenizer_report.json",
)

# 5. Combined model/readiness and tokenizer report
combined_report = ModelTokenizerReporter.run_model_tokenizer_analysis(
    stage="post_model",
    model=model,
    tokenizer=tokenizer,
    expected_training_method="qlora",
    per_device_batch_size=2,
    sequence_length=512,
    gradient_accumulation_steps=4,
    optimizer_name="paged_adamw_8bit",
    gradient_checkpointing=True,
    packing=True,
    run_disk_test=False,
    benchmark_gpu_links=False,
    save_combined_text_path="/content/model_tokenizer_report.txt",
)

# ModelTokenizerReporter.inspect_model_and_tokenizer()
'''.strip()
        print(example)


class DatasetTools:
    """Utilities for inspecting token lengths in training datasets."""

    @staticmethod
    def _get_text_values(dataset: Any, text_column: str) -> Any:
        """Return a column from a Hugging Face Dataset or pandas DataFrame."""
        if dataset is None:
            raise ValueError("dataset must not be None.")

        try:
            return dataset[text_column]
        except Exception as exc:
            available = getattr(dataset, "column_names", None)
            if available is None:
                available = getattr(dataset, "columns", None)
            raise KeyError(
                f"Column {text_column!r} was not found. Available columns: {available}"
            ) from exc

    @classmethod
    def compute_text_lengths(
        cls,
        dataset: Any,
        tokenizer: Any,
        *,
        text_column: str = "text",
        add_special_tokens: bool = False,
    ) -> list[int]:
        """Tokenize each valid text and return its token count."""
        if tokenizer is None:
            raise ValueError("tokenizer must not be None.")

        values = cls._get_text_values(dataset, text_column)
        lengths: list[int] = []

        for text in values:
            if text is None:
                continue

            # Skip pandas/NumPy NaN values.
            try:
                if text != text:
                    continue
            except Exception:
                pass

            token_ids = tokenizer.encode(
                str(text),
                add_special_tokens=add_special_tokens,
            )
            lengths.append(len(token_ids))

        if not lengths:
            raise ValueError(
                f"No valid texts were found in the {text_column!r} column."
            )
        return lengths

    @staticmethod
    def build_text_length_report(lengths: list[int]) -> dict[str, Any]:
        """Calculate descriptive token-length statistics."""
        if not lengths:
            raise ValueError("lengths must contain at least one value.")

        try:
            import numpy as np
        except ImportError as exc:
            raise ImportError("Install NumPy with: pip install numpy") from exc

        lengths_array = np.asarray(lengths, dtype=np.int64)
        frequency_counts = Counter(int(value) for value in lengths)
        highest_frequency = max(frequency_counts.values())
        modes = sorted(
            length
            for length, frequency in frequency_counts.items()
            if frequency == highest_frequency
        )

        return {
            "number_of_texts": int(lengths_array.size),
            "minimum_length": int(np.min(lengths_array)),
            "maximum_length": int(np.max(lengths_array)),
            "mean_length": float(np.mean(lengths_array)),
            "median_length": float(np.median(lengths_array)),
            "mode": modes,
            "mode_frequency": int(highest_frequency),
            "percentile_90": float(np.percentile(lengths_array, 90)),
            "percentile_95": float(np.percentile(lengths_array, 95)),
            "percentile_99": float(np.percentile(lengths_array, 99)),
        }

    @staticmethod
    def print_text_length_report(report: dict[str, Any]) -> None:
        """Print token-length statistics in a readable format."""
        print("=" * 60)
        print("TEXT LENGTH ANALYSIS REPORT")
        print("=" * 60)
        print(f"Number of texts : {report['number_of_texts']:,}")
        print(f"Shortest text   : {report['minimum_length']:,} tokens")
        print(f"Longest text    : {report['maximum_length']:,} tokens")
        print(f"Mean length     : {report['mean_length']:.2f} tokens")
        print(f"Median length   : {report['median_length']:.2f} tokens")
        print(f"Mode            : {report['mode']}")
        print(f"Mode frequency  : {report['mode_frequency']:,}")
        print("-" * 60)
        print(f"90th percentile : {report['percentile_90']:.2f} tokens")
        print(f"95th percentile : {report['percentile_95']:.2f} tokens")
        print(f"99th percentile : {report['percentile_99']:.2f} tokens")
        print("=" * 60)

    @staticmethod
    def plot_text_length_distribution(
        lengths: list[int],
        report: dict[str, Any],
        *,
        bins: int = 40,
        figure_size: tuple[float, float] = (11, 6),
    ) -> None:
        """Plot the token-length distribution and key statistics."""
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Install Matplotlib with: pip install matplotlib"
            ) from exc

        plt.figure(figsize=figure_size)
        plt.hist(lengths, bins=bins, edgecolor="black", alpha=0.8)
        plt.axvline(
            report["mean_length"],
            linestyle="--",
            linewidth=2,
            label=f"Mean: {report['mean_length']:.0f}",
        )
        plt.axvline(
            report["median_length"],
            linestyle=":",
            linewidth=2,
            label=f"Median: {report['median_length']:.0f}",
        )
        plt.axvline(
            report["percentile_95"],
            linestyle="-.",
            linewidth=2,
            label=f"95th percentile: {report['percentile_95']:.0f}",
        )
        plt.title("Distribution of Text Lengths")
        plt.xlabel("Number of Tokens")
        plt.ylabel("Number of Texts")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.show()

    @classmethod
    def analyze_text_lengths(
        cls,
        dataset: Any,
        tokenizer: Any,
        *,
        text_column: str = "text",
        add_special_tokens: bool = False,
        print_report: bool = True,
        plot: bool = True,
        bins: int = 40,
        figure_size: tuple[float, float] = (11, 6),
    ) -> tuple[list[int], dict[str, Any]]:
        """Compute lengths, build statistics, print them, and optionally plot."""
        lengths = cls.compute_text_lengths(
            dataset,
            tokenizer,
            text_column=text_column,
            add_special_tokens=add_special_tokens,
        )
        report = cls.build_text_length_report(lengths)

        if print_report:
            cls.print_text_length_report(report)
        if plot:
            cls.plot_text_length_distribution(
                lengths,
                report,
                bins=bins,
                figure_size=figure_size,
            )

        return lengths, report

    @staticmethod
    def how_to_use() -> None:
        """Print a complete dataset-analysis example."""
        example = r'''
from llm_training_toolkit import DatasetTools

# Complete analysis
lengths, length_report = DatasetTools.analyze_text_lengths(
    dataset=formatted_dataset,
    tokenizer=tokenizer,
    text_column="text",
    add_special_tokens=False,
    print_report=True,
    plot=True,
    bins=40,
)

# Individual steps for more control
lengths = DatasetTools.compute_text_lengths(
    formatted_dataset,
    tokenizer,
    text_column="text",
)
length_report = DatasetTools.build_text_length_report(lengths)
DatasetTools.print_text_length_report(length_report)
DatasetTools.plot_text_length_distribution(lengths, length_report)
'''.strip()
        print(example)


__all__ = ["ModelTokenizerReporter", "DatasetTools"]
