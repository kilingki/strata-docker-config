"""Strata serve.server runconfig.json generation."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from controller.config import ConfigError, Settings

STRATA_MAX_CTX = 524_288
KV_RESIDENT_MIN_CTX = 65_536


def discover_vision_exe(settings: Settings) -> str:
    if settings.vision_exe:
        return settings.vision_exe
    pattern = Path(settings.strata_components_dir) / "shapes" / "q4_lite" / "engine"
    matches = sorted(pattern.glob("*/strata-vision"))
    if not matches:
        raise ConfigError(
            f"VISION_ENABLED=1 but strata-vision binary was not found under {pattern}"
        )
    return str(matches[-1])


def build_runconfig(settings: Settings, *, vision_exe: str | None = None) -> dict[str, Any]:
    if settings.model_format == "gguf":
        args = [
            "--pack",
            settings.pack_dir,
            "--native",
            settings.native_model_file,
            "--native-dense-gguf",
            settings.native_model_file,
            "--ple-gguf",
            settings.ple_gguf_file,
            "--expert-profile",
            settings.expert_profile_file,
            "--expert-cache",
            settings.expert_cache,
            "--prefill",
            str(settings.prefill_chunk),
            "--vram-reserve-mib",
            str(settings.vram_reserve_mib),
            "--kv",
            settings.kv_cache_dtype,
        ]
        if settings.vision_enabled:
            args.append("--vision")
        if not settings.mtp_enabled:
            args.extend(["--spec", "2"])
        args.extend(["--max-context", str(settings.max_context)])
        if settings.kv_resident > 0 and settings.max_context >= KV_RESIDENT_MIN_CTX:
            args.extend(["--kv-resident", str(settings.kv_resident)])
    else:
        clamped_ctx = min(settings.max_context, STRATA_MAX_CTX)
        args = [
            "--model",
            settings.strata_model_file,
            "--ple-gguf",
            settings.ple_gguf_file,
            "--max-ctx",
            str(clamped_ctx),
            "--kv",
            settings.kv_cache_dtype,
        ]
        if settings.vram_reserve_mib > 0:
            args.extend(["--vram-reserve", str(settings.vram_reserve_mib)])

    cfg: dict[str, Any] = {
        "exe": settings.engine_exe,
        "args": args,
        "cwd": settings.strata_terminal_dir,
        "tokenizer": settings.tokenizer_dir,
        "model_name": settings.served_model_name,
        "arch": settings.arch,
        "port": settings.port,
        "host": settings.host,
        "drafting": "off",
        "effort": settings.effort,
        "thinking": "off" if settings.effort == "off" else "on",
    }
    if settings.served_model_aliases:
        cfg["aliases"] = list(settings.served_model_aliases)

    if settings.model_format == "gguf" and settings.vision_enabled:
        resolved_vision = vision_exe if vision_exe is not None else discover_vision_exe(settings)
        cfg["vision"] = {
            "exe": resolved_vision,
            "mmproj": settings.vision_mmproj_file,
            "model": settings.native_model_file,
            "gpu": settings.vision_gpu,
            "max_tokens": settings.vision_max_tokens,
            "threads": settings.vision_threads,
        }

    if settings.mtp_enabled and settings.mtp_path:
        cfg["qwen4_mtp"] = settings.mtp_path
        cfg["qwen4_mtp_mode"] = settings.mtp_mode
        if settings.model_format == "gguf":
            cfg["qwen4_mtp_spec"] = settings.mtp_spec_k

    return cfg


def write_runconfig(settings: Settings, *, vision_exe: str | None = None) -> Path:
    payload = build_runconfig(settings, vision_exe=vision_exe)
    target = Path(settings.runconfig_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".strata-runconfig-",
        suffix=".json",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target
