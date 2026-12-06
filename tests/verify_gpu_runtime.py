"""Stage 2 GPU verification harness for strata-docker-config."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx


def query_gpu_mib() -> tuple[int, int, int]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    first = out.splitlines()[0]
    total, used, free = (int(part.strip()) for part in first.split(","))
    return total, used, free


def query_ram_mib() -> tuple[int, int, int]:
    out = subprocess.check_output(["free", "-m"], text=True)
    for line in out.splitlines():
        if line.startswith("Mem:"):
            parts = line.split()
            return int(parts[1]), int(parts[2]), int(parts[6])
    raise RuntimeError("failed to parse free -m output")


class GpuSampler:
    def __init__(self, interval: float = 0.5) -> None:
        self.interval = interval
        self._stop = threading.Event()
        self.samples: list[int] = []
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "GpuSampler":
        self.samples.append(query_gpu_mib()[1])
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.samples.append(query_gpu_mib()[1])

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.samples.append(query_gpu_mib()[1])
            except Exception:
                pass

    @property
    def peak_mib(self) -> int:
        return max(self.samples) if self.samples else query_gpu_mib()[1]


def encode_image_data_uri(image_path: Path) -> str:
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    suffix = image_path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def build_filler_prompt(target_tokens: int, needle: str) -> str:
    # Mix diverse numeric/word patterns so compression/repetition stays non-trivial.
    unit_lines: list[str] = []
    topics = [
        "telemetry",
        "calibration",
        "schedule",
        "inventory",
        "dispatch",
        "archive",
        "voltage",
        "thermal",
    ]
    # ~14 tokens per line roughly; refine using target_tokens * 4.2 chars heuristic
    approx_chars = int(target_tokens * 4.1)
    chunks: list[str] = []
    total_chars = 0
    idx = 0
    needle_inserted = False
    needle_pos = int(approx_chars * 0.25)
    while total_chars < approx_chars:
        if not needle_inserted and total_chars >= needle_pos:
            line = f"[CRITICAL RECORD] Verification code for sector-7 is: {needle}. Remember {needle}.\n"
            needle_inserted = True
        else:
            topic = topics[idx % len(topics)]
            line = (
                f"Entry {idx:06d} | module={topic}-{(idx * 17) % 97:02d} | "
                f"metric={(idx * 313) % 9973:04d} | status=nominal | note=log-item-{idx % 29}\n"
            )
        chunks.append(line)
        total_chars += len(line)
        idx += 1
    if not needle_inserted:
        chunks.insert(len(chunks) // 4, f"[CRITICAL RECORD] Verification code for sector-7 is: {needle}.\n")
    unit_lines.append("You are reading a long system log. Locate the CRITICAL RECORD.\n")
    unit_lines.extend(chunks)
    unit_lines.append(
        "\nQuestion: What is the exact verification code for sector-7 in the CRITICAL RECORD? "
        "Reply with only the code."
    )
    return "".join(unit_lines)


def cmd_smoke(base_url: str, image_path: Path) -> None:
    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(600.0)) as client:
        pre_gpu = query_gpu_mib()
        pre_ram = query_ram_mib()
        print(f"PRE_LOAD gpu_used_mib={pre_gpu[1]} gpu_free_mib={pre_gpu[2]} ram_used_mib={pre_ram[1]} ram_avail_mib={pre_ram[2]}")

        t0 = time.monotonic()
        with GpuSampler(0.5) as sampler:
            load_resp = client.post("/control/load", json={})
        load_sec = time.monotonic() - t0
        load_resp.raise_for_status()
        post_gpu = query_gpu_mib()
        post_ram = query_ram_mib()
        print(
            f"LOAD ok status={load_resp.json()} elapsed_s={load_sec:.2f} "
            f"load_peak_mib={sampler.peak_mib} post_used_mib={post_gpu[1]} "
            f"ram_used_mib={post_ram[1]} ram_avail_mib={post_ram[2]}"
        )

        models_resp = client.get("/v1/models")
        models_resp.raise_for_status()
        print("MODELS:", json.dumps(models_resp.json(), ensure_ascii=False))

        # Text non-stream
        t0 = time.monotonic()
        with GpuSampler(0.25) as sampler:
            text_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "max_tokens": 128,
                    "temperature": 0.2,
                    "messages": [{"role": "user", "content": "Explain Mixture-of-Experts in two short sentences."}],
                },
            )
        text_sec = time.monotonic() - t0
        text_resp.raise_for_status()
        text_json = text_resp.json()
        print(
            f"TEXT_NON_STREAM elapsed_s={text_sec:.2f} peak_mib={sampler.peak_mib} "
            f"usage={text_json.get('usage')} content={text_json['choices'][0]['message']['content']!r}"
        )

        # Text stream
        t0 = time.monotonic()
        first_tok = None
        chunks = []
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "qwen4-35b-a3b",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            },
        ) as stream_resp:
            stream_resp.raise_for_status()
            for line in stream_resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                delta = obj["choices"][0]["delta"].get("content")
                if delta:
                    if first_tok is None:
                        first_tok = time.monotonic() - t0
                    chunks.append(delta)
        stream_sec = time.monotonic() - t0
        print(
            f"TEXT_STREAM elapsed_s={stream_sec:.2f} ttft_s={first_tok or 0:.2f} "
            f"content={''.join(chunks)!r}"
        )

        # Vision smoke test
        data_uri = encode_image_data_uri(image_path)
        t0 = time.monotonic()
        with GpuSampler(0.25) as sampler:
            vis_resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "max_tokens": 128,
                    "temperature": 0.2,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe what animal is in this image in one short sentence."},
                                {"type": "image_url", "image_url": {"url": data_uri}},
                            ],
                        }
                    ],
                },
            )
        vis_sec = time.monotonic() - t0
        vis_resp.raise_for_status()
        vis_json = vis_resp.json()
        print(
            f"VISION elapsed_s={vis_sec:.2f} peak_mib={sampler.peak_mib} "
            f"usage={vis_json.get('usage')} content={vis_json['choices'][0]['message']['content']!r}"
        )


def cmd_needle(base_url: str, target_tokens: int, needle: str) -> None:
    prompt = build_filler_prompt(target_tokens, needle)
    print(f"NEEDLE_START target_tokens={target_tokens} prompt_chars={len(prompt)}")
    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(900.0)) as client:
        t0 = time.monotonic()
        with GpuSampler(0.5) as sampler:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
        elapsed = time.monotonic() - t0
        if resp.status_code != 200:
            print(f"NEEDLE_ERROR status={resp.status_code} body={resp.text[:500]}")
            raise SystemExit(1)
        data = resp.json()
        usage = data.get("usage") or {}
        content = data["choices"][0]["message"]["content"]
        ram = query_ram_mib()
        ptok = usage.get("prompt_tokens", 0)
        ctok = usage.get("completion_tokens", 0)
        passed = needle in content
        print(
            f"NEEDLE_RESULT target={target_tokens} prompt_tokens={ptok} completion_tokens={ctok} "
            f"elapsed_s={elapsed:.2f} overall_pp_tok_s={(ptok / elapsed) if elapsed else 0:.1f} "
            f"vram_peak_mib={sampler.peak_mib} ram_used_mib={ram[1]} ram_avail_mib={ram[2]} "
            f"passed={passed} content={content!r}"
        )


def cmd_speed(base_url: str, label: str, max_tokens: int) -> None:
    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(300.0)) as client:
        prompt = "Write a concise technical overview of transformer key-value cache quantization and speculative decoding."
        # Warmup
        client.post(
            "/v1/chat/completions",
            json={"model": "qwen4-35b-a3b", "max_tokens": 32, "messages": [{"role": "user", "content": "Hello"}]},
        ).raise_for_status()
        t0 = time.monotonic()
        with GpuSampler(0.25) as sampler:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
        elapsed = time.monotonic() - t0
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        ctok = usage.get("completion_tokens", 0)
        print(
            f"SPEED_{label} completion_tokens={ctok} elapsed_s={elapsed:.2f} "
            f"tok_s={(ctok / elapsed) if elapsed else 0:.1f} vram_peak_mib={sampler.peak_mib} "
            f"usage={usage}"
        )


def cmd_rounds(base_url: str, image_path: Path, rounds: int) -> None:
    data_uri = encode_image_data_uri(image_path)
    with httpx.Client(base_url=base_url, timeout=httpx.Timeout(300.0)) as client:
        for r in range(1, rounds + 1):
            pre_gpu = query_gpu_mib()
            pre_ram = query_ram_mib()
            t_load = time.monotonic()
            with GpuSampler(0.5) as load_sampler:
                load_resp = client.post("/control/load", json={})
            load_sec = time.monotonic() - t_load
            load_resp.raise_for_status()

            with GpuSampler(0.25) as infer_sampler:
                r1 = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen4-35b-a3b",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": f"Round {r}: reply OK."}],
                    },
                )
                r1.raise_for_status()
                r2 = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "qwen4-35b-a3b",
                        "max_tokens": 64,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "Name the animal in one word."},
                                    {"type": "image_url", "image_url": {"url": data_uri}},
                                ],
                            }
                        ],
                    },
                )
                r2.raise_for_status()

            st_ready = client.get("/control/status").json()
            assert st_ready == {
                "state": "ready",
                "residency": "resident",
                "active_requests": 0,
                "last_error": None,
            }, st_ready

            t_unload = time.monotonic()
            unload_resp = client.post("/control/unload", json={})
            unload_sec = time.monotonic() - t_unload
            unload_resp.raise_for_status()
            assert unload_resp.json() == {
                "state": "unloaded",
                "residency": "not_resident",
                "active_requests": 0,
                "last_error": None,
            }
            time.sleep(0.5)
            post_gpu = query_gpu_mib()
            post_ram = query_ram_mib()
            print(
                f"ROUND_{r} pre_mib={pre_gpu[1]} load_s={load_sec:.2f} load_peak_mib={load_sampler.peak_mib} "
                f"infer_peak_mib={infer_sampler.peak_mib} unload_s={unload_sec:.2f} "
                f"post_mib={post_gpu[1]} delta_mib={post_gpu[1] - pre_gpu[1]} "
                f"pre_ram_mib={pre_ram[1]} post_ram_mib={post_ram[1]}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8030")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--image", type=Path, required=True)

    p_needle = sub.add_parser("needle")
    p_needle.add_argument("--target-tokens", type=int, required=True)
    p_needle.add_argument("--needle", default="ORBITAL-KEY-7492-ALPHA")

    p_speed = sub.add_parser("speed")
    p_speed.add_argument("--label", default="RUN")
    p_speed.add_argument("--max-tokens", type=int, default=256)

    p_rounds = sub.add_parser("rounds")
    p_rounds.add_argument("--image", type=Path, required=True)
    p_rounds.add_argument("--rounds", type=int, default=3)

    args = ap.parse_args()
    if args.cmd == "smoke":
        cmd_smoke(args.base_url, args.image)
    elif args.cmd == "needle":
        cmd_needle(args.base_url, args.target_tokens, args.needle)
    elif args.cmd == "speed":
        cmd_speed(args.base_url, args.label, args.max_tokens)
    elif args.cmd == "rounds":
        cmd_rounds(args.base_url, args.image, args.rounds)


if __name__ == "__main__":
    main()
