#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compact pre-warmup helper for Qwen4-35B-A3B on Intel Gaudi2.

Sends targeted real OpenAI chat-completion requests covering the core interactive
prompt buckets (128..8192 tokens), long-context tilemax/exact QSA tiers (including
unaligned tail chunks), decode batch sizes (BS=1, 2, 4, 6, 8, 12 greedy + non-greedy),
and vision path so Synapse compiles and persists recipes to PT_HPU_RECIPE_CACHE_CONFIG
before real user traffic arrives.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import sys
import time
import urllib.error
import urllib.request


def _http_json(url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_health(base_url: str, timeout_s: float) -> None:
    deadline = time.perf_counter() + timeout_s
    url = f"{base_url.rstrip('/')}/health"
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server at {url} did not become healthy within {timeout_s:.0f}s")


def detect_model_name(base_url: str) -> str:
    models = _http_json(f"{base_url.rstrip('/')}/v1/models", timeout=15.0)
    data = models.get("data") or []
    if not data:
        raise RuntimeError(f"No models returned by {base_url}/v1/models")
    return str(data[0]["id"])


def make_prompt_of_approx_tokens(target_tokens: int, salt: str) -> str:
    # ~17 tokens per sentence for Qwen4 tokenizer.
    unit = (
        "Distributed systems balance latency, throughput, memory bandwidth, "
        "and cache locality across compute nodes. "
    )
    reps = max(1, (target_tokens - 34) // 17)
    return f"[{salt}] " + (unit * reps) + "Summarize in one sentence."


def send_chat(
    base_url: str,
    model: str,
    content,
    max_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> tuple[float, int]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if top_p is not None:
        payload["top_p"] = top_p
    t0 = time.perf_counter()
    res = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", payload, timeout=600.0)
    dt = time.perf_counter() - t0
    usage = res.get("usage") or {}
    comp = int(usage.get("completion_tokens", 0))
    return dt, comp


def measure_streaming_ttft(base_url: str, model: str, prompt: str, max_tokens: int = 128) -> tuple[float, float, int]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
    total = time.perf_counter() - t0
    return (ttft if ttft is not None else total), total, chunks


def make_test_png_b64() -> str:
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (320, 224), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.ellipse([20, 40, 140, 160], fill=(220, 30, 30))
        draw.rectangle([180, 40, 300, 160], fill=(30, 60, 220))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        # Fallback 1x1 red PNG if Pillow is not installed.
        return (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAE"
            "hQGAhKmMIQAAAABJRU5ErkJggg=="
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-warm Qwen4-35B-A3B Gaudi2 OpenAI server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="")
    parser.add_argument("--health-timeout", type=float, default=300.0)
    parser.add_argument(
        "--prompt-buckets",
        default="128,512,2048,4096,5120,6144,8192",
        help="Comma-separated Qwen4 prompt bucket ceilings to warm",
    )
    parser.add_argument(
        "--decode-batches",
        default="2,4,6,8,12",
        help="Comma-separated concurrent decode batch sizes to warm beyond BS=1",
    )
    parser.add_argument(
        "--long-ctx-buckets",
        default="8250,8600,24640,32896,98304,139264",
        help="Comma-separated long-context lengths to warm seq=128/512 Regime-1, small-tail bypass, and tilemax (128/768) or exact QSA buckets across 24K..139K",
    )
    parser.add_argument("--skip-vision", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"[warmup] Waiting for {args.base_url}/health ...", flush=True)
    wait_for_health(args.base_url, args.health_timeout)
    model = args.model or detect_model_name(args.base_url)
    print(f"[warmup] Server healthy. Model: {model}", flush=True)

    # 1. Warm BS=1 short prompt + multi-block decode (both greedy & non-greedy Top-K/Top-P).
    dt, ntok = send_chat(
        args.base_url,
        model,
        "Write a concise Python implementation of binary search with docstring.",
        max_tokens=160,
        temperature=0.0,
    )
    print(f"[warmup] BS=1 greedy prompt+decode (128 bucket, {ntok} tok): {dt:.2f}s", flush=True)
    dt, ntok = send_chat(
        args.base_url,
        model,
        "Write a concise Python implementation of merge sort with docstring.",
        max_tokens=96,
        temperature=1.0,
        top_k=20,
        top_p=0.95,
    )
    print(f"[warmup] BS=1 non-greedy prompt+decode ({ntok} tok): {dt:.2f}s", flush=True)

    # 2. Warm core prompt length buckets (512..8192) and long-context QSA tiers (t_q=32, small-tail, t_q=16).
    for bucket in [int(x) for x in args.prompt_buckets.split(",") if x.strip()]:
        if bucket <= 128:
            continue
        approx_tokens = max(129, int(bucket * 0.90))
        prompt = make_prompt_of_approx_tokens(approx_tokens, salt=f"warm-p{bucket}")
        dt, ntok = send_chat(args.base_url, model, prompt, max_tokens=16)
        print(f"[warmup] Prompt bucket {bucket:4d} (~{approx_tokens:4d} tok): {dt:.2f}s ({ntok} out)", flush=True)

    for lctx in [int(x) for x in args.long_ctx_buckets.split(",") if x.strip()]:
        if lctx <= 8192:
            continue
        prompt = make_prompt_of_approx_tokens(lctx, salt=f"warm-lctx{lctx}")
        dt, ntok = send_chat(args.base_url, model, prompt, max_tokens=16, temperature=1.0, top_k=20, top_p=0.95)
        print(f"[warmup] Long-ctx QSA bucket (~{lctx:6d} tok): {dt:.2f}s ({ntok} out)", flush=True)

    # 3. Warm concurrent decode batch sizes (BS=2, 4, 6, 8) for both greedy & non-greedy,
    #    plus concurrent 2048-chunk partial prefill + decode interleaving.
    for bs in [int(x) for x in args.decode_batches.split(",") if x.strip()]:
        if bs <= 1:
            continue
        for mode_name, temp, tk, tp in (("greedy", 0.0, None, None), ("top-k", 1.0, 20, 0.95)):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
                futs = [
                    pool.submit(
                        send_chat,
                        args.base_url,
                        model,
                        f"List {i + 6} key architectural principles of modern CPUs ({mode_name}-{bs}-{i}).",
                        48,
                        temp,
                        tk,
                        tp,
                    )
                    for i in range(bs)
                ]
                results = [f.result() for f in futs]
            dt = time.perf_counter() - t0
            tot_toks = sum(r[1] for r in results)
            print(f"[warmup] Concurrent BS={bs} ({mode_name}): {dt:.2f}s ({tot_toks} tok)", flush=True)

    # Warm concurrent partial-prefill (2048-token threshold) + active decode interleaving.
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(
                send_chat,
                args.base_url,
                model,
                make_prompt_of_approx_tokens(9600, salt=f"warm-interleave-{i}"),
                48,
                1.0,
                20,
                0.95,
            )
            for i in range(2)
        ]
        results = [f.result() for f in futs]
    print(f"[warmup] Concurrent 2x9.6K partial-prefill interleave: {time.perf_counter() - t0:.2f}s", flush=True)

    # 4. Warm Vision path.
    if not args.skip_vision:
        b64 = make_test_png_b64()
        v_content = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Briefly name the shapes and colors."},
        ]
        dt, ntok = send_chat(args.base_url, model, v_content, max_tokens=32)
        print(f"[warmup] Vision (320x224): {dt:.2f}s ({ntok} out)", flush=True)

    # 5. Measure post-warmup streaming TTFT & decode throughput on a fresh prompt.
    ttft, total, chunks = measure_streaming_ttft(
        args.base_url,
        model,
        "Write a Python class for an LRU cache using OrderedDict with get and put methods.",
        max_tokens=160,
    )
    decode_s = max(total - ttft, 1e-6)
    print(
        f"[warmup] Post-warm check: TTFT={ttft*1000:.0f}ms, total={total:.2f}s, "
        f"chunks={chunks} (~{chunks/decode_s:.1f} chunks/s)",
        flush=True,
    )
    print(f"[warmup] Done in {time.perf_counter() - t_start:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
