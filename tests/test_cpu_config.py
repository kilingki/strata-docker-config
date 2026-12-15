import json
from pathlib import Path

import pytest

from controller.config import ConfigError, from_env, load_settings, settings_from_mapping
from controller.lifecycle import _serves_loaded_model
from controller.runconfig import build_runconfig, discover_vision_exe, write_runconfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu_config
def test_load_repo_profile_settings() -> None:
    cfg = load_settings(
        REPO_ROOT / "configs" / "common.env",
        REPO_ROOT / "configs" / "models" / "qwen4-35b-a3b-q5.env",
    )
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8001
    assert cfg.model_format == "gguf"
    assert cfg.served_model_name == "qwen4-35b-a3b-ud-q5_k_xl"
    assert cfg.served_model_aliases == ("qwen4-35b-a3b", "qwen-vlm")
    assert cfg.vram_reserve_mib == 2048
    assert cfg.kv_cache_dtype == "int8"
    assert cfg.max_context == 524288
    assert cfg.kv_resident == 32768
    assert cfg.vision_enabled is True
    assert cfg.mtp_enabled is True
    assert cfg.mtp_spec_k == 3
    assert cfg.logit_filter_enabled is True
    assert cfg.logit_filter_mode == "ko_en_symbols"
    assert cfg.logit_filter_bias == -100.0
    assert cfg.serve_argv("/tmp/rc.json") == [
        "/opt/strata/terminal/python/bin/python3",
        "-m",
        "serve.server",
        "--engine",
        "strata",
        "--config",
        "/tmp/rc.json",
        "--host",
        "127.0.0.1",
        "--port",
        "8001",
        "--no-api-key",
        "--offline",
    ]


@pytest.mark.cpu_config
def test_from_env_overrides_profile_values(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    (cfg_dir / "models").mkdir(parents=True)
    (cfg_dir / "common.env").write_text("HOST=127.0.0.1\nPORT=8001\n", encoding="utf-8")
    (cfg_dir / "models" / "demo.env").write_text(
        "SERVED_MODEL_NAME=qwen4-35b-a3b\nKV_CACHE_DTYPE=int8\nMAX_CONTEXT=131072\n",
        encoding="utf-8",
    )
    cfg = from_env(
        env={
            "CONFIG_DIR": str(cfg_dir),
            "MODEL_PROFILE": "demo",
            "KV_CACHE_DTYPE": "fp8",
            "MAX_CONTEXT": "524288",
            "MTP_ENABLED": "0",
        }
    )
    assert cfg.kv_cache_dtype == "fp8"
    assert cfg.max_context == 524288
    assert cfg.mtp_enabled is False


@pytest.mark.cpu_config
def test_model_env_cannot_override_host_or_port(tmp_path: Path) -> None:
    common = tmp_path / "common.env"
    model = tmp_path / "model.env"
    common.write_text("HOST=127.0.0.1\nPORT=8001\n", encoding="utf-8")
    model.write_text("SERVED_MODEL_NAME=qwen4\nPORT=9000\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="HOST, PORT|PORT"):
        load_settings(common, model)


@pytest.mark.cpu_config
@pytest.mark.parametrize(
    "bad_values",
    [
        {"MODEL_FORMAT": "vllm"},
        {"SERVED_MODEL_NAME": ""},
        {"KV_CACHE_DTYPE": "bf16"},
        {"EFFORT": "turbo"},
        {"MTP_MODE": "always"},
        {"PORT": "0"},
        {"MAX_CONTEXT": "0"},
        {"VRAM_RESERVE_MIB": "-1"},
        {"MODEL_FORMAT": "strata", "VISION_ENABLED": "1"},
        {"LOGIT_FILTER_MODE": "bad"},
        {"LOGIT_FILTER_BIAS": "5"},
        {"LOGIT_FILTER_BIAS": "-101"},
        {"MODEL_FORMAT": "strata", "LOGIT_FILTER_ENABLED": "1"},
    ],
)
def test_invalid_settings_rejected(bad_values: dict[str, str]) -> None:
    base = {"SERVED_MODEL_NAME": "qwen4-35b-a3b"}
    base.update(bad_values)
    with pytest.raises(ConfigError):
        settings_from_mapping(base)


@pytest.mark.cpu_config
def test_build_runconfig_gguf_vision_and_mtp_on() -> None:
    cfg = load_settings(
        REPO_ROOT / "configs" / "common.env",
        REPO_ROOT / "configs" / "models" / "qwen4-35b-a3b-q5.env",
    )
    rc = build_runconfig(cfg, vision_exe="/opt/strata/engine/strata-vision")
    assert rc["exe"] == "component:strata-q4-lite"
    assert rc["arch"] == "qwen4exp_q4_lite"
    assert rc["model_name"] == "qwen4-35b-a3b-ud-q5_k_xl"
    assert rc["aliases"] == ["qwen4-35b-a3b", "qwen-vlm"]
    assert "--vision" in rc["args"]
    assert "--spec" not in rc["args"]
    assert "--kv-resident" in rc["args"]
    assert rc["args"][rc["args"].index("--kv-resident") + 1] == "32768"
    assert rc["vision"]["gpu"] is False
    assert rc["vision"]["exe"] == "/opt/strata/engine/strata-vision"
    assert rc["qwen4_mtp"] == "/models/qwen4-35b-a3b/mtp-rt-e45bb95"
    assert rc["qwen4_mtp_spec"] == 3


@pytest.mark.cpu_config
def test_build_runconfig_gguf_mtp_off_uses_spec_2_and_short_ctx_omits_kv_resident() -> None:
    cfg = settings_from_mapping(
        {
            "SERVED_MODEL_NAME": "qwen4-35b-a3b",
            "MODEL_FORMAT": "gguf",
            "PACK_DIR": "/models/pack",
            "NATIVE_MODEL_FILE": "/models/trunk.gguf",
            "PLE_GGUF_FILE": "/models/ple.gguf",
            "EXPERT_PROFILE_FILE": "/models/profile.bin",
            "TOKENIZER_DIR": "/models/tok",
            "MAX_CONTEXT": "32768",
            "KV_RESIDENT": "32768",
            "VISION_ENABLED": "0",
            "MTP_ENABLED": "0",
        }
    )
    rc = build_runconfig(cfg)
    assert "--vision" not in rc["args"]
    assert "--kv-resident" not in rc["args"]
    assert rc["args"][rc["args"].index("--spec") + 1] == "2"
    assert "vision" not in rc
    assert "qwen4_mtp" not in rc


@pytest.mark.cpu_config
def test_build_runconfig_strata_format_clamps_context() -> None:
    cfg = settings_from_mapping(
        {
            "SERVED_MODEL_NAME": "qwen4-35b-a3b",
            "MODEL_FORMAT": "strata",
            "STRATA_MODEL_FILE": "/models/Balanced.strata",
            "PLE_GGUF_FILE": "/models/PLE-Q8_0.gguf",
            "TOKENIZER_DIR": "/models/tok",
            "MAX_CONTEXT": "1048576",
            "KV_CACHE_DTYPE": "fp8",
            "VRAM_RESERVE_MIB": "1024",
            "MTP_ENABLED": "1",
            "MTP_PATH": "/models/MTP.strata",
        }
    )
    rc = build_runconfig(cfg)
    assert rc["exe"] == "component:strata-q4-lite/strata-q4-lite"
    assert rc["args"] == [
        "--model",
        "/models/Balanced.strata",
        "--ple-gguf",
        "/models/PLE-Q8_0.gguf",
        "--max-ctx",
        "524288",
        "--kv",
        "fp8",
        "--vram-reserve",
        "1024",
    ]
    assert rc["qwen4_mtp"] == "/models/MTP.strata"
    assert "qwen4_mtp_spec" not in rc


@pytest.mark.cpu_config
def test_discover_vision_exe_and_atomic_write(tmp_path: Path) -> None:
    engine_dir = tmp_path / "components" / "shapes" / "q4_lite" / "engine" / "0.1.74-cuda13"
    engine_dir.mkdir(parents=True)
    vision_bin = engine_dir / "strata-vision"
    vision_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    out_path = tmp_path / "run" / "strata-runconfig.json"
    cfg = settings_from_mapping(
        {
            "SERVED_MODEL_NAME": "qwen4-35b-a3b",
            "STRATA_COMPONENTS_DIR": str(tmp_path / "components"),
            "RUNCONFIG_PATH": str(out_path),
            "VISION_ENABLED": "1",
            "VISION_MMPROJ_FILE": "/models/mmproj.gguf",
            "PACK_DIR": "/models/pack",
            "NATIVE_MODEL_FILE": "/models/trunk.gguf",
            "PLE_GGUF_FILE": "/models/ple.gguf",
            "EXPERT_PROFILE_FILE": "/models/profile.bin",
            "TOKENIZER_DIR": "/models/tok",
        }
    )
    assert discover_vision_exe(cfg) == str(vision_bin)
    written = write_runconfig(cfg)
    assert written == out_path
    loaded = json.loads(written.read_text(encoding="utf-8"))
    assert loaded["vision"]["exe"] == str(vision_bin)


@pytest.mark.cpu_config
def test_serves_loaded_model_requires_loaded_status() -> None:
    assert _serves_loaded_model({"data": [{"id": "qwen4-35b-a3b", "status": {"value": "loaded"}}]}, "qwen4-35b-a3b")
    assert not _serves_loaded_model({"data": [{"id": "qwen4-35b-a3b", "status": {"value": "unloaded"}}]}, "qwen4-35b-a3b")
    assert not _serves_loaded_model({"data": []}, "qwen4-35b-a3b")
