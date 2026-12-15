import asyncio
import json
from pathlib import Path

import pytest

from controller.logit_filter import LogitFilter, _bytes_to_unicode, build_banned_token_ids
from controller.main import create_app
from tests.fakes import CHAT, FakeUpstream, FakeWorker, client_for, settings


def _encode_bytes_as_gpt2_token(raw: bytes) -> str:
    b2u = {b: c for c, b in _bytes_to_unicode().items()}
    return "".join(b2u[b] for b in raw)


def _write_synthetic_tokenizer(tok_dir: Path) -> dict[str, int]:
    tok_dir.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, bytes, int]] = [
        ("special_hanzi", "中文".encode("utf-8"), 3),
        ("hangul_hi", "안녕".encode("utf-8"), 1),
        ("hangul_jamo", "\u1100".encode("utf-8"), 1),
        ("hangul_compat", "ㅋㅋ".encode("utf-8"), 1),
        ("english_api", b"API", 1),
        ("digits", b"123 ", 1),
        ("kr_brackets", "「안녕」【테스트】".encode("utf-8"), 1),
        ("symbols", "→※₩①😀·".encode("utf-8"), 1),
        ("partial_hangul", b"\xea\xb0", 1),
        ("partial_cont", b"\x80", 1),
        ("hanzi", "你好".encode("utf-8"), 1),
        ("hiragana", "あ".encode("utf-8"), 1),
        ("katakana", "カ".encode("utf-8"), 1),
        ("latin_accent_e", "é".encode("utf-8"), 1),
        ("latin_accent_u", "ü".encode("utf-8"), 1),
        ("latin_eszett", "ß".encode("utf-8"), 1),
        ("latin_ext_a", "ł".encode("utf-8"), 1),
        ("greek", "αΔ".encode("utf-8"), 1),
        ("micro", "µ".encode("utf-8"), 1),
        ("partial_latin_ext_a_lead", b"\xc5", 1),
        ("partial_greek_lead", b"\xce", 1),
        ("coptic", "ϣ".encode("utf-8"), 1),
        ("vietnamese", "ệ".encode("utf-8"), 1),
        ("latin_caron", "ǎ".encode("utf-8"), 1),
        ("cyrillic", "Привет".encode("utf-8"), 1),
        ("arabic", "مرحبا".encode("utf-8"), 1),
        ("thai", "สวัสดี".encode("utf-8"), 1),
        ("zh_period", "。".encode("utf-8"), 1),
        ("zh_comma", "，".encode("utf-8"), 1),
        ("zh_colon", "：".encode("utf-8"), 1),
        ("zh_excl", "！".encode("utf-8"), 1),
        ("zh_quest", "？".encode("utf-8"), 1),
        ("zh_enum", "、".encode("utf-8"), 1),
        ("cjk_radical", "⼀".encode("utf-8"), 1),
        ("broken_glyph", "\ufffd".encode("utf-8"), 1),
        ("partial_cjk_lead", b"\xe4\xb8", 1),
        ("partial_cyrillic_lead", b"\xd0", 1),
    ]
    vocab: dict[str, int] = {}
    token_types: list[int] = []
    name_to_id: dict[str, int] = {}
    for tid, (name, raw, ttype) in enumerate(specs):
        vocab[_encode_bytes_as_gpt2_token(raw)] = tid
        token_types.append(ttype)
        name_to_id[name] = tid
    (tok_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tok_dir / "token_type.json").write_text(json.dumps(token_types), encoding="utf-8")
    return name_to_id


class RecordingUpstream(FakeUpstream):
    def __init__(self) -> None:
        super().__init__()
        self.headers_list: list[dict[str, str]] = []

    async def open(self, method, path, headers, content, params):
        self.headers_list.append(dict(headers))
        return await super().open(method, path, headers, content, params)


@pytest.mark.cpu_config
def test_build_banned_token_ids_whitelist(tmp_path: Path) -> None:
    ids = _write_synthetic_tokenizer(tmp_path / "tok")
    banned = set(build_banned_token_ids(tmp_path / "tok", mode="ko_en_symbols"))

    expected_allowed = {
        "special_hanzi",
        "hangul_hi",
        "hangul_jamo",
        "hangul_compat",
        "english_api",
        "digits",
        "kr_brackets",
        "symbols",
        "partial_hangul",
        "partial_cont",
        "greek",
        "micro",
        "partial_greek_lead",
    }
    expected_banned = set(ids) - expected_allowed

    for name in expected_allowed:
        assert ids[name] not in banned, f"{name} should be allowed"
    for name in expected_banned:
        assert ids[name] in banned, f"{name} should be banned"


@pytest.mark.cpu_config
def test_apply_to_body_modes_and_bypass(tmp_path: Path) -> None:
    ids = _write_synthetic_tokenizer(tmp_path / "tok")
    lf = LogitFilter(tmp_path / "tok", mode="ko_en_symbols", bias=-100.0)
    hanzi_key = str(ids["hanzi"])
    hangul_key = str(ids["hangul_hi"])

    # Absent logit_bias -> fast splice
    raw = json.dumps(CHAT).encode("utf-8")
    patched = json.loads(lf.apply_to_body(raw).decode("utf-8"))
    assert patched["logit_bias"][hanzi_key] == -100
    assert hangul_key not in patched["logit_bias"]

    # null / {} / [] logit_bias -> full default injection
    for empty_val in (None, {}, []):
        body = json.dumps({**CHAT, "logit_bias": empty_val}).encode("utf-8")
        out = json.loads(lf.apply_to_body(body).decode("utf-8"))
        assert out["logit_bias"][hanzi_key] == -100

    # Non-empty dict merge -> caller wins
    dict_body = json.dumps({**CHAT, "logit_bias": {hanzi_key: 0, hangul_key: 5}}).encode("utf-8")
    dict_out = json.loads(lf.apply_to_body(dict_body).decode("utf-8"))
    assert dict_out["logit_bias"][hanzi_key] == 0
    assert dict_out["logit_bias"][hangul_key] == 5

    # Non-empty pair-list merge -> caller wins, False becomes -100
    list_body = json.dumps(
        {**CHAT, "logit_bias": [[ids["hanzi"], 1.5], [ids["hangul_hi"], False]]}
    ).encode("utf-8")
    list_out = json.loads(lf.apply_to_body(list_body).decode("utf-8"))
    assert list_out["logit_bias"][hanzi_key] == 1.5
    assert list_out["logit_bias"][hangul_key] == -100

    # Malformed logit_bias -> untouched so upstream handles validation
    bad_body = json.dumps({**CHAT, "logit_bias": "invalid"}).encode("utf-8")
    assert lf.apply_to_body(bad_body) == bad_body

    # Bypass header -> untouched
    assert lf.apply_to_body(raw, headers={"X-Strata-Logit-Filter": "off"}) == raw
    assert lf.apply_to_body(raw, headers={"x-strata-logit-filter": "0"}) == raw


@pytest.mark.cpu_control
def test_proxy_injects_logit_bias_and_respects_bypass_and_limits(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    ids = _write_synthetic_tokenizer(tok_dir)
    hanzi_key = str(ids["hanzi"])

    async def scenario() -> None:
        worker = FakeWorker()
        upstream = RecordingUpstream()
        cfg = settings(
            tokenizer_dir=str(tok_dir),
            logit_filter_enabled=True,
            logit_filter_mode="ko_en_symbols",
            logit_filter_bias=-100.0,
            max_body_bytes=128,
        )
        app = create_app(cfg, worker, upstream)
        async with client_for(app) as client:
            assert (await client.post("/control/load")).status_code == 200

            # GET /v1/models does not inject
            models_resp = await client.get("/v1/models")
            assert models_resp.status_code == 200
            assert upstream.bodies[-1] == b""

            # Generation endpoints inject logit_bias even when injected body > max_body_bytes
            for path, payload in (
                ("/v1/chat/completions", CHAT),
                ("/v1/responses", {"max_output_tokens": 16, "input": "hi"}),
                ("/v1/messages", {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
            ):
                resp = await client.post(path, json=payload)
                assert resp.status_code == 200
                forwarded = json.loads(upstream.bodies[-1].decode("utf-8"))
                assert forwarded["logit_bias"][hanzi_key] == -100
                assert len(upstream.bodies[-1]) > 128

            # Raw body larger than max_body_bytes is still rejected with 413
            oversized = await client.post("/v1/chat/completions", content=b"x" * 200)
            assert oversized.status_code == 413

            # Bypass header skips injection and is stripped before upstream
            bypass_resp = await client.post(
                "/v1/chat/completions",
                json=CHAT,
                headers={"X-Strata-Logit-Filter": "off"},
            )
            assert bypass_resp.status_code == 200
            forwarded_bypass = json.loads(upstream.bodies[-1].decode("utf-8"))
            assert "logit_bias" not in forwarded_bypass
            assert all(k.lower() != "x-strata-logit-filter" for k in upstream.headers_list[-1])

            await asyncio.sleep(0.02)
            assert (await client.get("/control/status")).json()["active_requests"] == 0
            assert (await client.post("/control/unload")).status_code == 200

    asyncio.run(scenario())


@pytest.mark.cpu_control
def test_proxy_filter_failure_releases_ticket_cleanly(tmp_path: Path) -> None:
    missing_tok = tmp_path / "missing-tok"

    async def scenario() -> None:
        worker = FakeWorker()
        upstream = RecordingUpstream()
        cfg = settings(
            tokenizer_dir=str(missing_tok),
            logit_filter_enabled=True,
        )
        app = create_app(cfg, worker, upstream)
        async with client_for(app) as client:
            assert (await client.post("/control/load")).status_code == 200
            resp = await client.post("/v1/chat/completions", json=CHAT)
            assert resp.status_code == 502
            status = (await client.get("/control/status")).json()
            assert status["state"] == "ready"
            assert status["active_requests"] == 0
            assert status["last_error"] is None
            assert upstream.calls == 0

    asyncio.run(scenario())
