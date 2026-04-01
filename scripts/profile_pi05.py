#!/usr/bin/env python3
"""
Profile π₀.₅ PyTorch model on NVIDIA Thor.

Completely standalone — does NOT import openpi.models or openpi.policies.
Directly instantiates PI0Pytorch using inline config, loads safetensors, runs inference.

Usage:
    cd /home/thor/striding/openpi
    .venv/bin/python scripts/profile_pi05.py --checkpoint /home/thor/pi05_pytorch/model.safetensors
"""

import argparse
import dataclasses
import time

import numpy as np
import safetensors.torch
import torch


# ──────────────────────────────────────────────
# Inline minimal config (avoids importing pi0_config which pulls in JAX)
# ──────────────────────────────────────────────
@dataclasses.dataclass
class MinimalPi0Config:
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 200
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "bfloat16"
    pi05: bool = True
    discrete_state_input: bool = True
    pytorch_compile_mode: str | None = None  # disable compile for profiling


# ──────────────────────────────────────────────
# Minimal Observation (duck-typed, avoids model.py JAX imports)
# ──────────────────────────────────────────────
@dataclasses.dataclass
class Observation:
    images: dict
    image_masks: dict
    state: object
    tokenized_prompt: object = None
    tokenized_prompt_mask: object = None
    token_ar_mask: object = None
    token_loss_mask: object = None


def get_gpu_mem_mb():
    return torch.cuda.memory_allocated() / 1024**2


IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def make_dummy_observation(batch_size: int, device: str, dtype: torch.dtype = torch.bfloat16) -> Observation:
    images = {}
    image_masks = {}
    for key in IMAGE_KEYS:
        images[key] = torch.randn(batch_size, 3, 224, 224, device=device, dtype=dtype)
        image_masks[key] = torch.ones(batch_size, dtype=torch.bool, device=device)

    state = torch.randn(batch_size, 32, device=device, dtype=dtype)
    tokens = torch.randint(0, 1000, (batch_size, 10), device=device, dtype=torch.int32)
    token_masks = torch.ones(batch_size, 10, dtype=torch.bool, device=device)

    return Observation(
        images=images,
        image_masks=image_masks,
        state=state,
        tokenized_prompt=tokens,
        tokenized_prompt_mask=token_masks,
    )


def profile(args):
    dev_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**2

    print("=" * 70)
    print(f"  π₀.₅ Profiling — {dev_name}")
    print("=" * 70)
    print(f"  Checkpoint    : {args.checkpoint}")
    print(f"  Dtype         : {args.dtype}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  Denoise steps : {args.num_steps}")
    print(f"  Warmup / Runs : {args.num_warmup} / {args.num_runs}")
    print(f"  Total VRAM    : {total_mem:.0f} MB")
    print("=" * 70)

    # ── 1. Load model ──
    print("\n[1/4] Loading model...")
    torch.cuda.reset_peak_memory_stats()
    mem_before = get_gpu_mem_mb()

    config = MinimalPi0Config(dtype=args.dtype)

    # Import PI0Pytorch (this import chain goes through gemma.py which needs flax,
    # but we already installed cpu-only jax+flax)
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    t0 = time.perf_counter()
    model = PI0Pytorch(config=config)
    safetensors.torch.load_model(model, args.checkpoint)

    target_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    model = model.to(args.device).eval()
    load_s = time.perf_counter() - t0

    mem_model = get_gpu_mem_mb() - mem_before
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Time       : {load_s:.2f}s")
    print(f"  Params     : {n_params / 1e9:.2f}B")
    print(f"  Model VRAM : {mem_model:.0f} MB")

    # ── 2. Warmup ──
    print(f"\n[2/4] Warmup ({args.num_warmup} runs)...")
    dev = torch.device(args.device)

    with torch.no_grad():
        for i in range(args.num_warmup):
            obs = make_dummy_observation(args.batch_size, args.device, target_dtype)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model.sample_actions(device=dev, observation=obs, num_steps=args.num_steps)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            print(f"  warmup {i+1}: {ms:.1f} ms")

    peak_warmup = torch.cuda.max_memory_allocated() / 1024**2
    print(f"  Peak VRAM  : {peak_warmup:.0f} MB")

    # ── 3. Timed runs ──
    print(f"\n[3/4] Timed runs ({args.num_runs})...")
    torch.cuda.reset_peak_memory_stats()
    latencies = []

    with torch.no_grad():
        for i in range(args.num_runs):
            obs = make_dummy_observation(args.batch_size, args.device, target_dtype)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            actions = model.sample_actions(device=dev, observation=obs, num_steps=args.num_steps)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            latencies.append(ms)
            if i < 3 or i == args.num_runs - 1:
                print(f"  run {i+1:2d}: {ms:.1f} ms  shape={tuple(actions.shape)}")

    peak_infer = torch.cuda.max_memory_allocated() / 1024**2
    lat = np.array(latencies)

    # ── 4. Results ──
    print(f"\n{'=' * 70}")
    print(f"  RESULTS")
    print(f"{'=' * 70}")
    print(f"")
    print(f"  Latency (ms)            | denoise_steps={args.num_steps}")
    print(f"    Mean     {lat.mean():8.1f}")
    print(f"    Median   {np.median(lat):8.1f}")
    print(f"    Std      {lat.std():8.1f}")
    print(f"    Min      {lat.min():8.1f}")
    print(f"    Max      {lat.max():8.1f}")
    print(f"    P95      {np.percentile(lat, 95):8.1f}")
    print(f"    P99      {np.percentile(lat, 99):8.1f}")
    print(f"")
    hz = 1000.0 / lat.mean()
    print(f"  Throughput")
    print(f"    Infer/sec       {hz:8.2f}")
    print(f"    Control freq    {hz:8.1f} Hz")
    print(f"    Per denoise     {lat.mean() / args.num_steps:8.1f} ms/step")
    print(f"")
    print(f"  GPU Memory")
    print(f"    Model           {mem_model:8.0f} MB")
    print(f"    Peak (infer)    {peak_infer:8.0f} MB")
    print(f"    Total VRAM      {total_mem:8.0f} MB")
    print(f"    Headroom        {total_mem - peak_infer:8.0f} MB")
    print(f"    Utilization     {peak_infer / total_mem * 100:7.1f}%")
    print(f"{'=' * 70}")

    # ── Optional: torch profiler trace ──
    if args.trace:
        print(f"\n[bonus] Generating torch profiler trace...")
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            with_stack=True,
        ) as prof:
            with torch.no_grad():
                obs = make_dummy_observation(args.batch_size, args.device, target_dtype)
                _ = model.sample_actions(device=dev, observation=obs, num_steps=args.num_steps)
                torch.cuda.synchronize()

        trace_path = "/home/thor/pi05_profile_trace.json"
        prof.export_chrome_trace(trace_path)
        print(f"  Trace saved to {trace_path}")
        print(f"  Open in chrome://tracing or https://ui.perfetto.dev")
        print()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=20))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Profile π₀.₅ on NVIDIA Thor")
    p.add_argument("--checkpoint", required=True, help="Path to model.safetensors")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--num-steps", type=int, default=10, help="Denoising steps")
    p.add_argument("--num-warmup", type=int, default=3)
    p.add_argument("--num-runs", type=int, default=10)
    p.add_argument("--trace", action="store_true", help="Export torch profiler chrome trace")
    args = p.parse_args()

    profile(args)
