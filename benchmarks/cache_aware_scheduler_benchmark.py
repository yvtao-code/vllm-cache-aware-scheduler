# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the experimental cache-aware scheduler prototype.

README:
1. Start a vLLM OpenAI-compatible server with prefix caching enabled.

   Baseline:
     VLLM_CACHE_AWARE_SCHEDULER=0 vllm serve <model> --enable-prefix-caching

   Cache-aware:
     VLLM_CACHE_AWARE_SCHEDULER=1 vllm serve <model> --enable-prefix-caching

2. Run this client against the server:

     .venv/bin/python benchmarks/cache_aware_scheduler_benchmark.py \
       --model <model> --workload shared_system_prompt --request-count 128 \
       --concurrency 32 --scheduler-mode cache-aware

3. To launch both server modes from this script, pass a serve command:

     .venv/bin/python benchmarks/cache_aware_scheduler_benchmark.py \
       --model <model> --scheduler-mode both \
       --serve-command "vllm serve <model> --enable-prefix-caching"
"""

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import aiohttp


@dataclass
class RequestResult:
    latency: float
    ttft: float | None
    output_tokens: int


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    rank = (len(sorted_values) - 1) * pct / 100
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = rank - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def build_prompt(workload: str, index: int) -> str:
    if workload == "no_shared_prefix":
        return (
            f"You are analyzing independent case {index}. "
            f"The random marker is case-{index:05d}. "
            "Summarize the likely risks and give one recommendation."
        )
    if workload == "shared_system_prompt":
        shared = (
            "System: You are a concise technical assistant. Always answer with "
            "a short diagnosis, key evidence, and one concrete next step. "
        )
        return (
            shared
            + f"User: Request {index} asks about a scheduler trace. "
            "Explain whether queueing or compute dominates."
        )
    if workload == "rag_shared_document":
        document = (
            "Document: Cache-aware scheduling improves workloads where many "
            "requests share a long prefix, such as a retrieved document or "
            "system prompt. The scheduler should prefer requests with larger "
            "local prefix-cache hits while aging long-waiting requests so low "
            "hit requests are not starved. This benchmark repeats the same "
            "document prefix and varies the final question. "
        ) * 24
        return (
            document
            + f"\nQuestion {index}: Which scheduler behavior matters most here?"
        )
    raise ValueError(f"Unknown workload: {workload}")


async def wait_for_server(base_url: str, timeout_s: float) -> None:
    deadline = time.perf_counter() + timeout_s
    url = f"{base_url.rstrip('/')}/v1/models"
    async with aiohttp.ClientSession() as session:
        while time.perf_counter() < deadline:
            try:
                async with session.get(url) as response:
                    if response.status < 500:
                        return
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(1)
    raise TimeoutError(f"Timed out waiting for vLLM server at {base_url}")


async def send_completion(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> RequestResult:
    url = f"{base_url.rstrip('/')}/v1/completions"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    ttft: float | None = None
    output_tokens = 0
    async with session.post(url, json=payload) as response:
        response.raise_for_status()
        async for raw_line in response.content:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[len("data: ") :]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            choices = chunk.get("choices") or []
            if choices and ttft is None:
                text = choices[0].get("text") or ""
                if text:
                    ttft = time.perf_counter() - start
            usage = chunk.get("usage") or {}
            output_tokens = max(output_tokens, usage.get("completion_tokens") or 0)
    latency = time.perf_counter() - start
    return RequestResult(latency=latency, ttft=ttft, output_tokens=output_tokens)


async def run_once(args: argparse.Namespace, scheduler_mode: str) -> dict[str, Any]:
    prompts = [build_prompt(args.workload, i) for i in range(args.request_count)]
    semaphore = asyncio.Semaphore(args.concurrency)

    async def bounded_request(prompt: str) -> RequestResult:
        async with semaphore:
            async with aiohttp.ClientSession() as session:
                return await send_completion(
                    session,
                    args.base_url,
                    args.model,
                    prompt,
                    args.max_tokens,
                )

    start = time.perf_counter()
    results = await asyncio.gather(*(bounded_request(prompt) for prompt in prompts))
    elapsed = time.perf_counter() - start
    latencies = [result.latency for result in results]
    ttfts = [result.ttft for result in results if result.ttft is not None]
    output_tokens = sum(result.output_tokens for result in results)
    return {
        "scheduler_mode": scheduler_mode,
        "workload": args.workload,
        "request_count": args.request_count,
        "concurrency": args.concurrency,
        "avg_latency": statistics.fmean(latencies) if latencies else 0.0,
        "p50_latency": percentile(latencies, 50),
        "p95_latency": percentile(latencies, 95),
        "p99_latency": percentile(latencies, 99),
        "avg_ttft": statistics.fmean(ttfts) if ttfts else None,
        "throughput_tokens_s": output_tokens / elapsed if elapsed > 0 else 0.0,
    }


def scheduler_modes(args: argparse.Namespace) -> Iterable[tuple[str, str | None]]:
    if args.scheduler_mode == "baseline":
        yield "baseline", "0"
    elif args.scheduler_mode == "cache-aware":
        yield "cache-aware", "1"
    elif args.scheduler_mode == "both":
        yield "baseline", "0"
        yield "cache-aware", "1"
    else:
        yield "current", None


async def run_with_optional_server(args: argparse.Namespace) -> None:
    all_results = []
    for label, env_value in scheduler_modes(args):
        process = None
        if args.serve_command:
            env = os.environ.copy()
            if env_value is not None:
                env["VLLM_CACHE_AWARE_SCHEDULER"] = env_value
            process = subprocess.Popen(args.serve_command, shell=True, env=env)
            await wait_for_server(args.base_url, args.server_timeout_s)
        result = await run_once(args, label)
        all_results.append(result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            await asyncio.sleep(args.server_restart_delay_s)

    if len(all_results) == 2:
        baseline, cache_aware = all_results
        comparison = {
            "latency_ratio_cache_aware_over_baseline": (
                cache_aware["avg_latency"] / baseline["avg_latency"]
                if baseline["avg_latency"]
                else None
            ),
            "throughput_ratio_cache_aware_over_baseline": (
                cache_aware["throughput_tokens_s"] / baseline["throughput_tokens_s"]
                if baseline["throughput_tokens_s"]
                else None
            ),
        }
        print(json.dumps(comparison, indent=2, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--workload",
        choices=["no_shared_prefix", "shared_system_prompt", "rag_shared_document"],
        default="shared_system_prompt",
    )
    parser.add_argument("--request-count", type=int, default=128)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument(
        "--scheduler-mode",
        choices=["baseline", "cache-aware", "both", "current"],
        default="current",
    )
    parser.add_argument(
        "--serve-command",
        help="Optional command to launch vLLM server for each scheduler mode.",
    )
    parser.add_argument("--server-timeout-s", type=float, default=300)
    parser.add_argument("--server-restart-delay-s", type=float, default=5)
    args = parser.parse_args()
    if args.scheduler_mode == "both" and not args.serve_command:
        parser.error("--scheduler-mode both requires --serve-command.")
    return args


if __name__ == "__main__":
    asyncio.run(run_with_optional_server(parse_args()))
