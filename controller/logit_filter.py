"""Proxy-level whitelist logit filter for Strata GGUF inference."""

from __future__ import annotations

import json
import logging
import threading
import unicodedata
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger("controller.logit_filter")

VALID_LOGIT_FILTER_MODES = frozenset({"ko_en_symbols"})
BYPASS_HEADER = "x-strata-logit-filter"
BYPASS_FALSE_VALUES = frozenset({"0", "false", "off", "no"})


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def is_allowed_ko_en_symbol_char(ch: str) -> bool:
    """Allow Hangul, ASCII, Greek, whitespace, and non-CJK symbols."""
    o = ord(ch)
    if 0x20 <= o <= 0x7E or ch in ("\t", "\n", "\r"):
        return True
    if (0xAC00 <= o <= 0xD7A3) or (0x3131 <= o <= 0x318E) or (0x1100 <= o <= 0x11FF):
        return True
    if (0x3008 <= o <= 0x3011) or (0x3014 <= o <= 0x301B):
        return True
    if o in (0x200D, 0xFE0E, 0xFE0F):
        return True
    # Greek without the Coptic letters, plus the micro sign. Accented Latin stays banned:
    # allowing it let Vietnamese words (sâu, bình) into Korean answers.
    if o == 0xB5 or (0x0370 <= o <= 0x03E1) or (0x03F0 <= o <= 0x03FF):
        return True
    if (
        o == 0xFFFD
        or (0x2E80 <= o <= 0x303F)
        or (0x3190 <= o <= 0x33FF)
        or (0xFE30 <= o <= 0xFE6F)
        or (0xFF00 <= o <= 0xFFEF)
    ):
        return False
    cat = unicodedata.category(ch)
    return cat[0] in ("P", "S", "Z") or cat == "No"


def _is_banned_partial_utf8(raw: bytes) -> bool:
    """Ban incomplete UTF-8 lead bytes for CJK Hanzi (0xE4..0xE9) and 2-byte foreign scripts.

    0xCE/0xCF (Greek) stay allowed, so those letters can be built byte by byte.
    """
    return any(
        (0xC4 <= b <= 0xCD) or (0xD0 <= b <= 0xDF) or (0xE4 <= b <= 0xE9) for b in raw
    )


def build_banned_token_ids(tokenizer_dir: str | Path, mode: str = "ko_en_symbols") -> list[int]:
    """Scan tokenizer vocab.json and token_type.json and return sorted token IDs to ban."""
    if mode not in VALID_LOGIT_FILTER_MODES:
        raise ValueError(f"unsupported logit filter mode: {mode!r}")

    tok_dir = Path(tokenizer_dir)
    vocab_path = tok_dir / "vocab.json"
    token_type_path = tok_dir / "token_type.json"

    with vocab_path.open("r", encoding="utf-8") as handle:
        vocab: dict[str, int] = json.load(handle)

    token_types: list[int] | None = None
    if token_type_path.is_file():
        with token_type_path.open("r", encoding="utf-8") as handle:
            loaded_types = json.load(handle)
        if isinstance(loaded_types, list):
            token_types = loaded_types

    u2b = _bytes_to_unicode()
    banned: list[int] = []

    for tok, tid in vocab.items():
        if token_types is not None and tid < len(token_types) and token_types[tid] != 1:
            continue
        try:
            raw = bytes(u2b[c] for c in tok)
        except KeyError:
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            if _is_banned_partial_utf8(raw):
                banned.append(tid)
            continue
        if not all(is_allowed_ko_en_symbol_char(ch) for ch in decoded):
            banned.append(tid)

    banned.sort()
    return banned


class LogitFilter:
    """Lazy-loading, thread-safe request body injector for standing logit_bias bans."""

    def __init__(
        self,
        tokenizer_dir: str | Path,
        *,
        mode: str = "ko_en_symbols",
        bias: float = -100.0,
    ) -> None:
        if mode not in VALID_LOGIT_FILTER_MODES:
            raise ValueError(f"unsupported logit filter mode: {mode!r}")
        self.tokenizer_dir = Path(tokenizer_dir)
        self.mode = mode
        self.bias: int | float = int(bias) if float(bias).is_integer() else float(bias)
        self._lock = threading.Lock()
        self._loaded = False
        self._banned_ids: list[int] = []
        self._default_bias: dict[str, int | float] = {}
        self._serialized_field: bytes = b""

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            banned_ids = build_banned_token_ids(self.tokenizer_dir, mode=self.mode)
            default_bias = {str(tid): self.bias for tid in banned_ids}
            serialized = json.dumps(default_bias, separators=(",", ":")).encode("utf-8")
            self._banned_ids = banned_ids
            self._default_bias = default_bias
            self._serialized_field = b'"logit_bias":' + serialized
            self._loaded = True
            logger.info(
                "Loaded logit filter: mode=%s bias=%s banned=%d tokenizer=%s",
                self.mode,
                self.bias,
                len(banned_ids),
                self.tokenizer_dir,
            )

    @property
    def banned_count(self) -> int:
        self.ensure_loaded()
        return len(self._banned_ids)

    @staticmethod
    def should_bypass(headers: Mapping[str, str] | None) -> bool:
        if not headers:
            return False
        for key, value in headers.items():
            if key.lower() == BYPASS_HEADER:
                return value.strip().lower() in BYPASS_FALSE_VALUES
        return False

    def apply_to_body(
        self,
        body: bytes,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> bytes:
        if not body or self.should_bypass(headers):
            return body
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return body
        if not isinstance(payload, dict):
            return body

        self.ensure_loaded()
        if not self._default_bias:
            return body

        if "logit_bias" not in payload:
            stripped = body.rstrip()
            if not stripped.endswith(b"}"):
                return body
            inner = stripped[:-1].rstrip()
            if inner == b"{":
                return b"{" + self._serialized_field + b"}"
            return stripped[:-1] + b"," + self._serialized_field + b"}"

        existing = payload["logit_bias"]
        if existing is None or existing == {} or existing == []:
            payload["logit_bias"] = self._default_bias
            return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

        if isinstance(existing, dict):
            merged: dict[str, int | float | object] = dict(self._default_bias)
            for key, value in existing.items():
                merged[str(key)] = value
            payload["logit_bias"] = merged
            return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

        if isinstance(existing, list):
            merged = dict(self._default_bias)
            for entry in existing:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    return body
                tok, value = entry
                if (
                    isinstance(tok, bool)
                    or not isinstance(tok, (int, str))
                    or not str(tok).isdigit()
                ):
                    return body
                if value is False:
                    merged[str(int(tok))] = -100
                elif not isinstance(value, bool) and isinstance(value, (int, float)):
                    merged[str(int(tok))] = value
                else:
                    return body
            payload["logit_bias"] = merged
            return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

        return body
