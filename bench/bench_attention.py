"""
Attention 算子性能基准测试
==========================

本脚本对比不同 Attention 实现的速度和显存占用。

测试对象：
  1. Naive Attention（我们的朴素实现）
     → 最慢，但最好理解

  2. PyTorch SDPA（scaled_dot_product_attention）
     → PyTorch 2.0+ 内置，自动选择最优后端

  3. SDPA 指定 FlashAttention 后端（仅 GPU）
     → FlashAttention v2，IO-aware 算法，目前最快

为什么 FlashAttention 快？
-------------------------
朴素 Attention 的瓶颈不是计算，而是内存访问（IO）。

朴素实现的内存访问模式：
  1. Q @ K^T → 写入 scores 矩阵到 HBM（GPU 显存）     ← 写
  2. 从 HBM 读取 scores → softmax → 写回 HBM           ← 读 + 写
  3. 从 HBM 读取 attn_weights @ V → 写入 output        ← 读 + 写
  总共 3 次读写 HBM，其中 scores 矩阵大小 = O(S²)

FlashAttention 的做法：
  - 把 Q, K, V 切成小块（tiles）
  - 每块在 GPU 的 SRAM（片上高速缓存，比 HBM 快 10x）中完成全部计算
  - 永远不把 S×S 的 scores 矩阵写到 HBM
  → IO 减少到 O(S) 级别

  HBM (显存): 容量大（80GB），但带宽"慢"（~2TB/s）
  SRAM (片上): 容量小（~20MB），但带宽"快"（~20TB/s）

  FlashAttention = 用 SRAM 代替 HBM 做 Attention → 快 3-10x

GEMM 性能对比：
  - 同时测试 FP32、FP16、BF16 的矩阵乘法速度
  - FP16 通常比 FP32 快 2-4x（因为 Tensor Core 加速）

运行方式：
    python bench/bench_attention.py

    建议在 GPU 上运行以获得有意义的结果。
    CPU 上也能运行，但 FlashAttention 不可用。
"""

import torch
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ops.attention import naive_attention


def benchmark_op(fn, warmup=10, repeat=100, label="", device="cpu"):
    """
    通用算子性能测试函数

    参数:
        fn:      要测试的函数（无参数，用 lambda 包装）
        warmup:  预热次数。前几次运行通常较慢（GPU 需要编译 kernel、
                 分配内存等），预热后的结果更稳定。
        repeat:  正式测试次数。多次取平均减少波动。
        label:   测试标签，用于打印。
        device:  设备类型，用于决定是否需要 cuda synchronize。

    返回:
        平均运行时间（毫秒）
    """
    # ===== 预热阶段 =====
    # GPU 首次运行 kernel 时需要编译（JIT compilation），
    # 还需要分配显存、加载数据到 GPU 等。
    # 预热确保这些一次性开销不影响计时。
    for _ in range(warmup):
        fn()

    # GPU 操作是异步的，需要 synchronize 等待所有操作完成
    if device == "cuda":
        torch.cuda.synchronize()

    # ===== 正式计时 =====
    start = time.perf_counter()
    for _ in range(repeat):
        fn()

    if device == "cuda":
        torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - start) / repeat * 1000

    print(f"  {label:<45} {elapsed_ms:>8.3f} ms")
    return elapsed_ms


def bench_attention():
    """
    Attention 算子性能对比

    对比 Naive Attention vs SDPA (vs FlashAttention) 在不同序列长度下的性能。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"设备: {device}")
    print(f"精度: {dtype}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    print()

    # 测试配置：不同序列长度
    # heads=32, head_dim=128 是 Llama-7B 的典型配置
    configs = [
        # (batch, heads, seq_len, head_dim, 说明)
        (1, 32, 128, 128, "短序列（单轮对话）"),
        (1, 32, 512, 128, "中等序列"),
        (1, 32, 1024, 128, "较长序列"),
        (1, 32, 2048, 128, "长序列（长文档）"),
    ]

    # 如果是 GPU 且显存足够，加入更长的序列
    if device == "cuda":
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
        if gpu_mem_gb > 16:
            configs.append((1, 32, 4096, 128, "超长序列"))

    print("=" * 70)
    print("Attention 性能对比")
    print("=" * 70)

    # 收集结果用于最后的汇总表格
    results = []

    for B, H, S, D, desc in configs:
        print(f"\n--- {desc}: batch={B}, heads={H}, seq_len={S}, head_dim={D} ---")

        Q = torch.randn(B, H, S, D, device=device, dtype=dtype)
        K = torch.randn(B, H, S, D, device=device, dtype=dtype)
        V = torch.randn(B, H, S, D, device=device, dtype=dtype)

        row = {"seq_len": S, "desc": desc}

        # 1. 朴素 Attention
        # 注意：长序列时朴素实现可能非常慢（O(S²)），
        # 超过 4096 可能需要等很久
        if S <= 2048 or device == "cpu":
            t_naive = benchmark_op(
                lambda: naive_attention(Q, K, V),
                label="Naive Attention (我们的实现)",
                device=device,
                warmup=5,
                repeat=20 if S <= 1024 else 5,
            )
            row["naive"] = t_naive
        else:
            print(f"  {'Naive Attention (跳过，太慢)':<45} {'---':>8}")
            row["naive"] = None

        # 2. PyTorch SDPA（自动选择最优后端）
        t_sdpa = benchmark_op(
            lambda: torch.nn.functional.scaled_dot_product_attention(Q, K, V),
            label="SDPA (自动后端)",
            device=device,
        )
        row["sdpa"] = t_sdpa

        # 3. 如果在 GPU 上，尝试指定 FlashAttention 后端
        if device == "cuda":
            try:
                # torch.backends.cuda.sdp_kernel 用于指定 SDPA 的后端
                # enable_flash=True: 强制使用 FlashAttention
                # enable_math=False: 禁止回退到数学实现
                # enable_mem_efficient=False: 禁止使用 memory-efficient 后端
                with torch.backends.cuda.sdp_kernel(
                    enable_flash=True,
                    enable_math=False,
                    enable_mem_efficient=False,
                ):
                    t_flash = benchmark_op(
                        lambda: torch.nn.functional.scaled_dot_product_attention(Q, K, V),
                        label="FlashAttention v2",
                        device=device,
                    )
                    row["flash"] = t_flash
            except RuntimeError as e:
                # FlashAttention 对硬件有要求（需要 Ampere+ GPU，即 SM >= 80）
                print(f"  {'FlashAttention (不可用: ' + str(e)[:30] + ')':<45}")
                row["flash"] = None
        else:
            row["flash"] = None

        # 计算加速比
        if row.get("naive") and row.get("sdpa"):
            speedup = row["naive"] / row["sdpa"]
            print(f"  {'→ SDPA vs Naive 加速比:':<45} {speedup:>7.1f}x")

        if row.get("naive") and row.get("flash"):
            speedup = row["naive"] / row["flash"]
            print(f"  {'→ FlashAttn vs Naive 加速比:':<45} {speedup:>7.1f}x")

        results.append(row)

    # ===== 汇总表格 =====
    print(f"\n{'=' * 70}")
    print("汇总")
    print(f"{'=' * 70}")
    print(f"  {'seq_len':>8} | {'Naive (ms)':>12} | {'SDPA (ms)':>12} | {'Flash (ms)':>12} | {'加速比':>8}")
    print(f"  {'-' * 8}-+-{'-' * 12}-+-{'-' * 12}-+-{'-' * 12}-+-{'-' * 8}")
    for r in results:
        naive_str = f"{r['naive']:.3f}" if r.get("naive") else "---"
        sdpa_str = f"{r['sdpa']:.3f}" if r.get("sdpa") else "---"
        flash_str = f"{r.get('flash', 0):.3f}" if r.get("flash") else "---"
        best = r.get("flash") or r.get("sdpa")
        speedup_str = f"{r['naive']/best:.1f}x" if r.get("naive") and best else "---"
        print(f"  {r['seq_len']:>8} | {naive_str:>12} | {sdpa_str:>12} | {flash_str:>12} | {speedup_str:>8}")


def bench_gemm():
    """
    GEMM (矩阵乘法) 不同精度的性能对比

    矩阵乘法是 Transformer 中计算量最大的操作。
    在 GPU 上：
      - FP16/BF16 可以用 Tensor Core 加速（通常快 2-4x）
      - INT8 可以用 INT8 Tensor Core（更快）

    Tensor Core 是 NVIDIA GPU 上的专用硬件单元，
    专门做 4x4 的矩阵乘法，一次计算完成。
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'=' * 70}")
    print("GEMM 不同精度性能对比")
    print(f"{'=' * 70}")

    # 4096x4096 是典型 LLM 的隐藏层大小（Llama-7B）
    M, N, K = 4096, 4096, 4096
    print(f"矩阵大小: ({M} x {K}) @ ({K} x {N})\n")

    # 测试各精度
    dtypes = [(torch.float32, "FP32")]

    # FP16 和 BF16 仅在支持时测试
    if device == "cuda" or True:  # CPU 也支持 FP16
        dtypes.append((torch.float16, "FP16"))

    try:
        _ = torch.tensor([1.0]).bfloat16()
        dtypes.append((torch.bfloat16, "BF16"))
    except RuntimeError:
        pass

    results = {}
    for dtype, name in dtypes:
        A = torch.randn(M, K, device=device, dtype=dtype)
        B = torch.randn(K, N, device=device, dtype=dtype)

        ms = benchmark_op(
            lambda: A @ B,
            label=f"GEMM {name}",
            device=device,
            warmup=5,
            repeat=20,
        )
        results[name] = ms

    # 打印加速比
    if "FP32" in results:
        print()
        for name, ms in results.items():
            if name != "FP32":
                speedup = results["FP32"] / ms
                print(f"  {name} vs FP32 加速比: {speedup:.1f}x")


def bench_kv_cache_speedup():
    """
    KV Cache 速度提升测试

    对比：
      - 全量 prefill（不用 cache，每次送完整序列）
      - 增量 decode（用 cache，只送 1 个新 token）

    预期：decode 应该比 prefill 快很多（只处理 1 个 token vs 整个序列）。
    但 decode 是"memory-bound"的——虽然计算少，但需要读取整个 KV Cache。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"\n{'=' * 70}")
    print("KV Cache 速度提升测试")
    print(f"{'=' * 70}")

    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            "gpt2", torch_dtype=dtype, local_files_only=True
        ).to(device).eval()
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained(
            "gpt2", torch_dtype=dtype
        ).to(device).eval()

    # 不同长度的 prompt
    prompts = {
        "短 prompt (10 tokens)": "Hello world, how are you today?",
        "中 prompt (30 tokens)": "The quick brown fox jumps over the lazy dog. " * 3,
        "长 prompt (60 tokens)": "In machine learning, a neural network is a " * 6,
    }

    for desc, prompt in prompts.items():
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        seq_len = input_ids.shape[1]
        print(f"\n--- {desc} (实际 {seq_len} tokens) ---")

        with torch.no_grad():
            # 全量 prefill
            t_prefill = benchmark_op(
                lambda: model(input_ids),
                label="Prefill (全量计算)",
                device=device,
                warmup=5,
                repeat=50,
            )

            # 先做一次 prefill 获取 cache
            outputs = model(input_ids, use_cache=True)
            past = outputs.past_key_values
            last_token = outputs.logits[:, -1, :].argmax(-1, keepdim=True)

            # 增量 decode（只送 1 个 token）
            t_decode = benchmark_op(
                lambda: model(last_token, past_key_values=past, use_cache=True),
                label="Decode (增量，1 token + cache)",
                device=device,
                warmup=5,
                repeat=50,
            )

            speedup = t_prefill / max(t_decode, 0.001)
            print(f"  {'→ Prefill vs Decode:':<45} {speedup:>7.1f}x")


if __name__ == "__main__":
    bench_attention()
    bench_gemm()
    bench_kv_cache_speedup()
