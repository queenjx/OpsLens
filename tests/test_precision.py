"""
精度对比测试
============

核心问题：为了加速推理，我们经常使用低精度浮点数（FP16、BF16）代替 FP32。
但低精度意味着更少的位数来表示数值，必然引入误差。
这个误差有多大？在什么条件下会变得不可接受？

浮点精度基础知识：
-----------------
  FP32（单精度）：1 符号位 + 8 指数位 + 23 尾数位 = 32 位
    → 有效数字约 7 位，范围 ±3.4e38
    → 最高精度，但最慢、最占显存

  FP16（半精度）：1 符号位 + 5 指数位 + 10 尾数位 = 16 位
    → 有效数字约 3 位，范围 ±65504
    → 速度快 2x，显存省一半，但容易溢出

  BF16（Brain Float 16）：1 符号位 + 8 指数位 + 7 尾数位 = 16 位
    → 有效数字约 2 位，范围和 FP32 一样（±3.4e38）
    → 不容易溢出，但精度比 FP16 更低
    → Google 为 TPU 设计，在训练中广泛使用

  INT8（8位整数）：8 位，范围 -128~127
    → 速度最快，但精度损失最大
    → 通常用于量化推理

对推理引擎的意义：
    选择精度 = 在"速度"和"质量"之间做权衡。
    本测试量化这个权衡：精度降低后，输出到底差了多少？

运行方式：
    pytest tests/test_precision.py -v -s
    （-s 参数显示 print 输出，方便查看误差数值）
"""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ops.attention import naive_attention


# ==================== 测试参数 ====================
# 根据设备选择测试规模
# CPU 上 FP16 计算非常慢（没有 Tensor Core），需要缩小矩阵
# GPU 上可以放开到更大的 seq_len
_ON_GPU = torch.cuda.is_available()

PRECISION_SHAPES = [
    # (batch, heads, seq_len, head_dim)
    (1, 8, 128, 64),      # 短序列
    (1, 16, 256, 64),     # 中等序列
    (1, 32, 512, 128),    # 较长序列，类似 Llama-7B 配置
] + ([
    (1, 32, 2048, 128),   # 长序列（仅 GPU）
] if _ON_GPU else [])


class TestFP16Precision:
    """
    FP16 精度测试

    FP16 是最常用的推理精度。本测试量化 FP16 相对于 FP32 的误差。
    """

    @pytest.mark.parametrize("B,H,S,D", PRECISION_SHAPES)
    def test_fp16_attention_error(self, B, H, S, D):
        """
        测试：FP16 Attention 的相对误差是否在可接受范围内

        计算步骤：
          1. 用 FP32 计算 Attention（标准答案）
          2. 用 FP16 计算 Attention
          3. 将 FP16 结果转回 FP32
          4. 计算两者的相对误差

        相对误差 = |FP32 - FP16| / |FP32|
        """
        torch.manual_seed(42)
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        # FP32 结果（标准答案）
        out_fp32 = naive_attention(Q, K, V)

        # FP16 结果（被测对象）
        # .half() 将 FP32 转为 FP16，.float() 转回 FP32 以便比较
        out_fp16 = naive_attention(Q.half(), K.half(), V.half()).float()

        # 计算相对误差
        # 分母加 1e-8 防止除零
        rel_error = (out_fp32 - out_fp16).abs() / (out_fp32.abs() + 1e-8)
        avg_err = rel_error.mean().item()
        max_err = rel_error.max().item()

        # 过滤近零值后的最大误差（更有意义）
        # 当 FP32 输出接近 0 时（如 0.000001），即使绝对误差很小（如 0.0001），
        # 相对误差也会爆炸：0.0001 / 0.000001 = 100x
        # 这不是真正的精度问题，而是相对误差指标的局限性
        # 解决方案：过滤掉 |FP32| < 0.01 的近零值，只看“有意义的”输出
        significant_mask = out_fp32.abs() > 0.01
        if significant_mask.any():
            max_err_filtered = rel_error[significant_mask].max().item()
        else:
            max_err_filtered = max_err

        # 打印误差信息（方便调试和收集数据）
        print(f"\n  FP16 精度 shape=({B},{H},{S},{D}): "
              f"avg_err={avg_err:.6f}, max_err_raw={max_err:.2f}, "
              f"max_err_filtered={max_err_filtered:.6f}")

        # 断言：平均相对误差 < 1%，过滤后最大相对误差 < 10%
        assert avg_err < 0.01, \
            f"FP16 平均相对误差 {avg_err:.4f} 超过 1%"
        assert max_err_filtered < 0.10, \
            f"FP16 过滤近零值后最大相对误差 {max_err_filtered:.4f} 超过 10%"

    @pytest.mark.parametrize("B,H,S,D", PRECISION_SHAPES)
    def test_fp16_no_nan_inf(self, B, H, S, D):
        """
        测试：FP16 Attention 不应产生 NaN 或 Inf

        FP16 的范围只有 ±65504，很容易在中间计算中溢出。
        例如 Q @ K^T 的结果如果超过 65504，就会变成 inf，
        后续 softmax(inf) = NaN。

        PyTorch 的实现会自动处理这个问题（通过缩放），
        本测试验证这一点。
        """
        torch.manual_seed(42)
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        out = naive_attention(Q.half(), K.half(), V.half())

        assert not torch.isnan(out).any(), \
            f"FP16 Attention 出现 NaN！shape=({B},{H},{S},{D})"
        assert not torch.isinf(out).any(), \
            f"FP16 Attention 出现 Inf！shape=({B},{H},{S},{D})"


class TestBF16Precision:
    """
    BF16 精度测试

    BF16 (Brain Float 16) 是 Google 为 TPU 设计的格式。
    它的指数位和 FP32 一样（8 位），所以范围大不容易溢出，
    但尾数位只有 7 位（FP16 有 10 位），所以精度更低。

    注意：BF16 需要 PyTorch 支持，某些旧 CPU 可能不支持。
    """

    @pytest.mark.parametrize("B,H,S,D", PRECISION_SHAPES)
    def test_bf16_attention_error(self, B, H, S, D):
        """
        测试：BF16 Attention 的相对误差

        预期：BF16 的平均误差比 FP16 更大（因为尾数位更少），
        但不应该出现溢出（因为指数位和 FP32 一样）。
        """
        # 检查 BF16 是否可用
        if not torch.cuda.is_available():
            # CPU 上 BF16 可能不支持或很慢
            try:
                _ = torch.tensor([1.0]).bfloat16()
            except RuntimeError:
                pytest.skip("当前设备不支持 BF16")

        torch.manual_seed(42)
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        out_fp32 = naive_attention(Q, K, V)
        out_bf16 = naive_attention(
            Q.bfloat16(), K.bfloat16(), V.bfloat16()
        ).float()

        rel_error = (out_fp32 - out_bf16).abs() / (out_fp32.abs() + 1e-8)
        avg_err = rel_error.mean().item()
        max_err = rel_error.max().item()

        # 同样过滤近零值（原理同 FP16 测试）
        significant_mask = out_fp32.abs() > 0.01
        if significant_mask.any():
            max_err_filtered = rel_error[significant_mask].max().item()
        else:
            max_err_filtered = max_err

        print(f"\n  BF16 精度 shape=({B},{H},{S},{D}): "
              f"avg_err={avg_err:.6f}, max_err_raw={max_err:.2f}, "
              f"max_err_filtered={max_err_filtered:.6f}")

        # BF16 精度低于 FP16，容差放宽
        assert avg_err < 0.05, \
            f"BF16 平均相对误差 {avg_err:.4f} 超过 5%"
        assert max_err_filtered < 0.50, \
            f"BF16 过滤近零值后最大相对误差 {max_err_filtered:.4f} 超过 50%"


class TestPrecisionTrend:
    """
    精度趋势测试

    研究误差是否随序列长度增长。
    这对推理引擎很重要：如果长序列下精度显著衰减，
    那么长上下文场景（128K tokens）可能需要更高精度。
    """

    def test_error_grows_with_seq_len(self):
        """
        测试：FP16 精度误差随序列长度的变化趋势

        预期：序列越长，softmax 的累积误差越大。
        因为 softmax 需要对整行做归一化，行越长，
        小数值的相对误差对结果的影响越大。

        这是一个"趋势测试"——我们不是在找 bug，
        而是在量化一个已知的现象，帮助做出精度策略决策。
        """
        # CPU 上 seq_len=4096 的 FP16 Attention 非常慢，缩小范围
        seq_lens = [64, 128, 256, 512, 1024] + ([2048, 4096] if _ON_GPU else [])
        errors = {}

        print("\n  序列长度 vs FP16 误差趋势:")
        print(f"  {'seq_len':>8} | {'avg_rel_error':>14} | {'max_rel_error':>14}")
        print(f"  {'-' * 8}-+-{'-' * 14}-+-{'-' * 14}")

        for S in seq_lens:
            torch.manual_seed(42)
            Q = torch.randn(1, 8, S, 64)
            K = torch.randn(1, 8, S, 64)
            V = torch.randn(1, 8, S, 64)

            out_fp32 = naive_attention(Q, K, V)
            out_fp16 = naive_attention(Q.half(), K.half(), V.half()).float()

            rel_err = (out_fp32 - out_fp16).abs() / (out_fp32.abs() + 1e-8)
            avg = rel_err.mean().item()
            mx = rel_err.max().item()
            errors[S] = avg

            print(f"  {S:>8} | {avg:>14.8f} | {mx:>14.8f}")

        # 验证趋势：长序列的误差应该 >= 短序列
        # （允许小幅波动，所以用最长和最短比较）
        assert errors[seq_lens[-1]] >= errors[seq_lens[0]] * 0.5, (
            f"预期长序列({seq_lens[-1]})误差 >= 短序列({seq_lens[0]})误差的一半，"
            f"但实际 {errors[seq_lens[-1]]:.8f} vs {errors[seq_lens[0]]:.8f}"
        )

    def test_fp16_vs_bf16_comparison(self):
        """
        测试：FP16 vs BF16 的精度对比

        直接对比两种半精度格式在 Attention 算子上的表现：
        - FP16：精度高（10 位尾数），但容易溢出
        - BF16：精度低（7 位尾数），但不容易溢出

        这个对比帮助我们做精度策略选择。
        """
        try:
            _ = torch.tensor([1.0]).bfloat16()
        except RuntimeError:
            pytest.skip("当前设备不支持 BF16")

        print("\n  FP16 vs BF16 精度对比:")
        print(f"  {'seq_len':>8} | {'FP16_avg_err':>14} | {'BF16_avg_err':>14} | {'BF16/FP16':>10}")
        print(f"  {'-' * 8}-+-{'-' * 14}-+-{'-' * 14}-+-{'-' * 10}")

        for S in [128, 512, 2048]:
            torch.manual_seed(42)
            Q = torch.randn(1, 8, S, 64)
            K = torch.randn(1, 8, S, 64)
            V = torch.randn(1, 8, S, 64)

            out_fp32 = naive_attention(Q, K, V)

            out_fp16 = naive_attention(Q.half(), K.half(), V.half()).float()
            out_bf16 = naive_attention(
                Q.bfloat16(), K.bfloat16(), V.bfloat16()
            ).float()

            err_fp16 = ((out_fp32 - out_fp16).abs() / (out_fp32.abs() + 1e-8)).mean().item()
            err_bf16 = ((out_fp32 - out_bf16).abs() / (out_fp32.abs() + 1e-8)).mean().item()
            ratio = err_bf16 / max(err_fp16, 1e-10)

            print(f"  {S:>8} | {err_fp16:>14.8f} | {err_bf16:>14.8f} | {ratio:>9.1f}x")


class TestGEMMPrecision:
    """
    矩阵乘法 (GEMM) 精度测试

    GEMM (General Matrix Multiply) 是 Transformer 中计算量最大的操作。
    每个 Attention 层有 4 个 GEMM：Q/K/V 投影 + 输出投影。
    每个 FFN 层有 2-3 个 GEMM。

    本测试验证不同精度下 GEMM 的误差。
    """

    @pytest.mark.parametrize("M,N,K", [
        (128, 768, 768),       # 小矩阵（GPT-2 隐藏层大小）
        (256, 2048, 2048),     # 中等矩阵
        (512, 4096, 4096),     # 大矩阵（Llama-7B 隐藏层大小）
    ])
    def test_gemm_fp16_error(self, M, N, K):
        """
        测试：FP16 矩阵乘法的精度

        矩阵乘法 C = A @ B 中，每个元素是 K 个乘法的累加：
          C[i][j] = sum(A[i][k] * B[k][j] for k in range(K))

        当 K 很大时，累加的舍入误差会积累。
        本测试量化这个累积误差。
        """
        torch.manual_seed(42)
        A = torch.randn(M, K)
        B = torch.randn(K, N)

        # FP32 结果
        C_fp32 = A @ B

        # FP16 结果
        C_fp16 = (A.half() @ B.half()).float()

        rel_error = (C_fp32 - C_fp16).abs() / (C_fp32.abs() + 1e-8)
        avg_err = rel_error.mean().item()
        max_err = rel_error.max().item()

        print(f"\n  GEMM FP16 ({M}x{K} @ {K}x{N}): "
              f"avg_err={avg_err:.6f}, max_err={max_err:.6f}")

        assert avg_err < 0.02, f"GEMM FP16 平均误差 {avg_err:.4f} 超过 2%"
