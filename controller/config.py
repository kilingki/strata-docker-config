"""Profile parsing, validation, and Strata serve argv construction.

HOST/PORT belong to configs/common.env. A model profile that overrides them
is rejected. Both Unsloth GGUF (`strata`) and `.strata` (`strata-q4-lite`)
profiles are supported through MODEL_FORMAT.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from controller.logit_filter import VALID_LOGIT_FILTER_MODES


class ConfigError(ValueError):
    """Raised when controller or model profile configuration is invalid."""


VALID_FORMATS = frozenset({"gguf", "strata"})
VALID_KV_FORMATS = frozenset({"int8", "fp16", "k8v4", "fp8", "q4_0"})
VALID_EFFORTS = frozenset({"off", "low", "high", "xhigh"})
VALID_MTP_MODES = frozenset({"auto", "on", "off"})


def parse_env_file(path: str | Path) -> dict[str, str]:
    values: dict[str, str] = {}
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigError(f"env file does not exist: {file_path}")
    for lineno, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ConfigError(f"{file_path}:{lineno}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "").isalnum():
            raise ConfigError(f"{file_path}:{lineno}: invalid key")
        values[key] = _unquote(value.strip())
    return values


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(values: Mapping[str, str], key: str, default: int) -> int:
    raw = str(values.get(key, default)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc


def _parse_float(values: Mapping[str, str], key: str, default: float) -> float:
    raw = str(values.get(key, default)).strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    strata_python: str = "/opt/strata/terminal/python/bin/python3"
    strata_terminal_dir: str = "/opt/strata/terminal"
    strata_components_dir: str = "/opt/strata/components"
    runconfig_path: str = "/tmp/strata-runconfig.json"
    load_timeout_sec: float = 300.0
    unload_timeout_sec: float = 30.0
    kill_grace_sec: float = 5.0
    host: str = "127.0.0.1"
    port: int = 8001
    max_active_requests: int = 1
    max_body_bytes: int = 67_108_864
    max_output_tokens: int = 32_768
    require_explicit_output_limit: bool = False
    health_probe_interval_sec: float = 5.0
    health_probe_timeout_sec: float = 10.0
    health_probe_failures: int = 3
    stream_buffer_max_bytes: int = 4_194_304
    strata_offline: bool = True

    model_format: str = "gguf"
    served_model_name: str = ""
    served_model_aliases: tuple[str, ...] = ()
    arch: str = "qwen4exp_q4_lite"
    engine_exe: str = "component:strata-q4-lite"

    # GGUF format fields
    pack_dir: str = ""
    native_model_file: str = ""
    ple_gguf_file: str = ""
    expert_profile_file: str = ""
    tokenizer_dir: str = ""
    expert_cache: str = "auto"
    prefill_chunk: int = 4096
    vram_reserve_mib: int = 2048
    kv_cache_dtype: str = "int8"
    max_context: int = 262144
    kv_resident: int = 32768
    effort: str = "off"

    # Standalone .strata format field
    strata_model_file: str = ""

    # Vision (GGUF cpu mmproj)
    vision_enabled: bool = False
    vision_exe: str = ""
    vision_mmproj_file: str = ""
    vision_gpu: bool = False
    vision_max_tokens: int = 1024
    vision_threads: int = 8

    # MTP speculative drafter
    mtp_enabled: bool = True
    mtp_path: str = ""
    mtp_mode: str = "auto"
    mtp_spec_k: int = 3

    # Proxy-level logit filter
    logit_filter_enabled: bool = False
    logit_filter_mode: str = "ko_en_symbols"
    logit_filter_bias: float = -100.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.model_format not in VALID_FORMATS:
            raise ConfigError(
                f"MODEL_FORMAT must be one of {sorted(VALID_FORMATS)}, got {self.model_format!r}"
            )
        if not self.served_model_name.strip():
            raise ConfigError("SERVED_MODEL_NAME is required")
        if self.kv_cache_dtype not in VALID_KV_FORMATS:
            raise ConfigError(
                f"KV_CACHE_DTYPE must be one of {sorted(VALID_KV_FORMATS)}, got {self.kv_cache_dtype!r}"
            )
        if self.effort not in VALID_EFFORTS:
            raise ConfigError(
                f"EFFORT must be one of {sorted(VALID_EFFORTS)}, got {self.effort!r}"
            )
        if self.mtp_mode not in VALID_MTP_MODES:
            raise ConfigError(
                f"MTP_MODE must be one of {sorted(VALID_MTP_MODES)}, got {self.mtp_mode!r}"
            )
        if not (1 <= self.port <= 65535):
            raise ConfigError(f"PORT must be in 1..65535, got {self.port}")
        if self.max_context <= 0:
            raise ConfigError("MAX_CONTEXT must be positive")
        if self.vram_reserve_mib < 0:
            raise ConfigError("VRAM_RESERVE_MIB must not be negative")
        if self.kv_resident < 0:
            raise ConfigError("KV_RESIDENT must not be negative")
        if self.prefill_chunk <= 0:
            raise ConfigError("PREFILL_CHUNK must be positive")
        if self.load_timeout_sec <= 0:
            raise ConfigError("LOAD_TIMEOUT_SEC must be positive")
        if self.unload_timeout_sec <= 0:
            raise ConfigError("UNLOAD_TIMEOUT_SEC must be positive")
        if self.kill_grace_sec <= 0:
            raise ConfigError("KILL_GRACE_SEC must be positive")
        if self.max_active_requests < 1:
            raise ConfigError("MAX_ACTIVE_REQUESTS must be at least 1")
        if self.max_body_bytes <= 0:
            raise ConfigError("MAX_BODY_BYTES must be positive")
        if self.max_output_tokens <= 0:
            raise ConfigError("MAX_OUTPUT_TOKENS must be positive")
        if self.stream_buffer_max_bytes <= 0:
            raise ConfigError("STREAM_BUFFER_MAX_BYTES must be positive")
        if self.vision_enabled and self.model_format == "strata":
            raise ConfigError("VISION_ENABLED is not supported for MODEL_FORMAT=strata in v0.2.27")
        if self.mtp_spec_k <= 0:
            raise ConfigError("MTP_SPEC_K must be positive")
        if self.logit_filter_mode not in VALID_LOGIT_FILTER_MODES:
            raise ConfigError(
                f"LOGIT_FILTER_MODE must be one of {sorted(VALID_LOGIT_FILTER_MODES)}, got {self.logit_filter_mode!r}"
            )
        if not math.isfinite(self.logit_filter_bias) or not (-100.0 <= self.logit_filter_bias <= 0.0):
            raise ConfigError(
                f"LOGIT_FILTER_BIAS must be a finite number in -100..0, got {self.logit_filter_bias!r}"
            )
        if self.logit_filter_enabled and self.model_format == "strata":
            raise ConfigError("LOGIT_FILTER_ENABLED is not supported for MODEL_FORMAT=strata in v0.2.27")

    @property
    def strata_base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def serve_argv(self, runconfig_path: str | Path | None = None) -> list[str]:
        cfg_path = str(runconfig_path if runconfig_path is not None else self.runconfig_path)
        argv = [
            self.strata_python,
            "-m",
            "serve.server",
            "--engine",
            "strata",
            "--config",
            cfg_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--no-api-key",
        ]
        if self.strata_offline:
            argv.append("--offline")
        return argv

    def required_paths(self) -> list[tuple[str, str, bool]]:
        """Return (label, path, is_dir) tuples that must exist before launching serve.server."""
        items: list[tuple[str, str, bool]] = []
        if self.model_format == "gguf":
            items.extend(
                [
                    ("PACK_DIR", self.pack_dir, True),
                    ("NATIVE_MODEL_FILE", self.native_model_file, False),
                    ("PLE_GGUF_FILE", self.ple_gguf_file, False),
                    ("EXPERT_PROFILE_FILE", self.expert_profile_file, False),
                    ("TOKENIZER_DIR", self.tokenizer_dir, True),
                ]
            )
            if self.vision_enabled:
                items.append(("VISION_MMPROJ_FILE", self.vision_mmproj_file, False))
            if self.mtp_enabled and self.mtp_path:
                items.append(("MTP_PATH", self.mtp_path, True))
        else:
            items.extend(
                [
                    ("STRATA_MODEL_FILE", self.strata_model_file, False),
                    ("PLE_GGUF_FILE", self.ple_gguf_file, False),
                    ("TOKENIZER_DIR", self.tokenizer_dir, True),
                ]
            )
            if self.mtp_enabled and self.mtp_path:
                items.append(("MTP_PATH", self.mtp_path, False))
        return items


def load_settings(common_path: str | Path, model_path: str | Path) -> Settings:
    common = parse_env_file(common_path)
    model = parse_env_file(model_path)
    forbidden = sorted(key for key in ("HOST", "PORT") if key in model)
    if forbidden:
        raise ConfigError(
            "model env must not set " + ", ".join(forbidden) + "; configs/common.env owns them"
        )
    merged = dict(common)
    merged.update(model)
    return settings_from_mapping(merged)


def settings_from_mapping(values: Mapping[str, str]) -> Settings:
    def pick(name: str, default: str = "") -> str:
        raw = values.get(name, default)
        return str(raw).strip() if raw is not None else default

    aliases_raw = pick("SERVED_MODEL_ALIASES", "")
    aliases = tuple(item.strip() for item in aliases_raw.split(",") if item.strip())

    model_format = pick("MODEL_FORMAT", "gguf").lower()
    default_exe = (
        "component:strata-q4-lite/strata-q4-lite"
        if model_format == "strata"
        else "component:strata-q4-lite"
    )

    return Settings(
        strata_python=pick("STRATA_PYTHON", "/opt/strata/terminal/python/bin/python3"),
        strata_terminal_dir=pick("STRATA_TERMINAL_DIR", "/opt/strata/terminal"),
        strata_components_dir=pick("STRATA_COMPONENTS_DIR", "/opt/strata/components"),
        runconfig_path=pick("RUNCONFIG_PATH", "/tmp/strata-runconfig.json"),
        load_timeout_sec=_parse_float(values, "LOAD_TIMEOUT_SEC", 300.0),
        unload_timeout_sec=_parse_float(values, "UNLOAD_TIMEOUT_SEC", 30.0),
        kill_grace_sec=_parse_float(values, "KILL_GRACE_SEC", 5.0),
        host=pick("HOST", "127.0.0.1"),
        port=_parse_int(values, "PORT", 8001),
        max_active_requests=_parse_int(values, "MAX_ACTIVE_REQUESTS", 1),
        max_body_bytes=_parse_int(values, "MAX_BODY_BYTES", 67_108_864),
        max_output_tokens=_parse_int(values, "MAX_OUTPUT_TOKENS", 32_768),
        require_explicit_output_limit=_truthy(pick("REQUIRE_EXPLICIT_OUTPUT_LIMIT", "0")),
        health_probe_interval_sec=_parse_float(values, "HEALTH_PROBE_INTERVAL_SEC", 5.0),
        health_probe_timeout_sec=_parse_float(values, "HEALTH_PROBE_TIMEOUT_SEC", 10.0),
        health_probe_failures=_parse_int(values, "HEALTH_PROBE_FAILURES", 3),
        stream_buffer_max_bytes=_parse_int(values, "STREAM_BUFFER_MAX_BYTES", 4_194_304),
        strata_offline=_truthy(pick("STRATA_OFFLINE", "1")),
        model_format=model_format,
        served_model_name=pick("SERVED_MODEL_NAME", ""),
        served_model_aliases=aliases,
        arch=pick("ARCH", "qwen4exp_q4_lite"),
        engine_exe=pick("ENGINE_EXE", default_exe),
        pack_dir=pick("PACK_DIR", ""),
        native_model_file=pick("NATIVE_MODEL_FILE", ""),
        ple_gguf_file=pick("PLE_GGUF_FILE", ""),
        expert_profile_file=pick("EXPERT_PROFILE_FILE", ""),
        tokenizer_dir=pick("TOKENIZER_DIR", ""),
        expert_cache=pick("EXPERT_CACHE", "auto"),
        prefill_chunk=_parse_int(values, "PREFILL_CHUNK", 4096),
        vram_reserve_mib=_parse_int(values, "VRAM_RESERVE_MIB", 2048),
        kv_cache_dtype=pick("KV_CACHE_DTYPE", "int8").lower(),
        max_context=_parse_int(values, "MAX_CONTEXT", 262144),
        kv_resident=_parse_int(values, "KV_RESIDENT", 32768),
        effort=pick("EFFORT", "off").lower(),
        strata_model_file=pick("STRATA_MODEL_FILE", ""),
        vision_enabled=_truthy(pick("VISION_ENABLED", "0")),
        vision_exe=pick("VISION_EXE", ""),
        vision_mmproj_file=pick("VISION_MMPROJ_FILE", ""),
        vision_gpu=_truthy(pick("VISION_GPU", "0")),
        vision_max_tokens=_parse_int(values, "VISION_MAX_TOKENS", 1024),
        vision_threads=_parse_int(values, "VISION_THREADS", 8),
        mtp_enabled=_truthy(pick("MTP_ENABLED", "1")),
        mtp_path=pick("MTP_PATH", ""),
        mtp_mode=pick("MTP_MODE", "auto").lower(),
        mtp_spec_k=_parse_int(values, "MTP_SPEC_K", 3),
        logit_filter_enabled=_truthy(pick("LOGIT_FILTER_ENABLED", "0")),
        logit_filter_mode=pick("LOGIT_FILTER_MODE", "ko_en_symbols").lower(),
        logit_filter_bias=_parse_float(values, "LOGIT_FILTER_BIAS", -100.0),
    )


def from_env(
    env: Mapping[str, str] | None = None,
    config_dir: str | Path | None = None,
) -> Settings:
    source = os.environ if env is None else env
    raw_dir = str(config_dir) if config_dir is not None else source.get("CONFIG_DIR", "").strip()
    if raw_dir:
        profile = source.get("MODEL_PROFILE", "qwen4-35b-a3b").strip() or "qwen4-35b-a3b"
        root = Path(raw_dir)
        common = parse_env_file(root / "common.env")
        model = parse_env_file(root / "models" / f"{profile}.env")
        forbidden = sorted(key for key in ("HOST", "PORT") if key in model)
        if forbidden:
            raise ConfigError(
                "model env must not set " + ", ".join(forbidden) + "; configs/common.env owns them"
            )
        merged = dict(common)
        merged.update(model)
        for key, value in source.items():
            if key not in {"CONFIG_DIR", "MODEL_PROFILE"}:
                merged[key] = value
        return settings_from_mapping(merged)
    return settings_from_mapping(dict(source))
