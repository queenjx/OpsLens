"""
Attention 算子正确性测试
========================

核心思想：
    我们有一个"朴素实现"（naive_attention），它直接按数学公式计算，
    虽然慢，但一定是正确的。

    PyTorch 提供了优化版本 scaled_dot_product_attention（简称 SDPA），
    它内部可能使用 FlashAttention、Memory-Efficient Attention 等加速算法。

    本测试验证：优化版本的输出是否和朴素实现一致？
    如果一致，说明优化没有破坏正确性。

测试矩阵：
    我们用 @pytest.mark.parametrize 生成多种输入形状组合：
    - 不同 batch_size：单请求 vs 多请求
    - 不同 head 数量：少 head（GQA）vs 多 head（MHA）
    - 不同序列长度：短/中/长
    - 不同 head_dim：64 / 128

    这样一份测试代码就覆盖了 N 种场景，而不需要写 N 个测试函数。

运行方式：
    pytest tests/test_correctness.py -v
"""

import torch
import pytest
import sys
import os

# 将项目根目录加入 Python 路径，以便导入 ops 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ops.attention import naive_attention, naive_softmax, stable_softmax


# ==================== 测试参数矩阵 ====================
# 每一组 (batch_size, num_heads, seq_len, head_dim) 代表一种测试场景
# pytest 会自动为每种组合生成一个独立的测试用例
ATTENTION_SHAPES = [
    # (batch, heads, seq_len, head_dim)  — 场景说明
    (1, 8, 64, 64),      # 最小场景：1个请求，短序列
    (1, 8, 256, 64),     # 中等序列
    (1, 8, 512, 64),     # 较长序列
    (2, 16, 128, 128),   # 多 batch + 多 head + 大 head_dim
    (1, 32, 256, 128),   # 类似 Llama-7B 的配置（32 个 head，head_dim=128）
    (4, 8, 64, 64),      # 大 batch（模拟并发请求）
]


class TestAttentionCorrectness:
    """
    Attention 算子正确性测试类

    测试策略：用朴素实现作为 baseline（标准答案），
    验证 PyTorch 的优化实现 SDPA 的输出是否与之一致。
    """

    @pytest.mark.parametrize("B,H,S,D", ATTENTION_SHAPES)
    def test_naive_vs_sdpa(self, B, H, S, D):
        """
        测试：朴素 Attention vs PyTorch SDPA

        SDPA (Scaled Dot-Product Attention) 是 PyTorch 2.0+ 引入的高性能接口，
        它会自动选择最优的后端实现：
          - FlashAttention v2（Ampere+ GPU，最快）
          - Memory-Efficient Attention（xFormers）
          - 数学实现（fallback，等价于朴素实现）

        本测试验证：无论 SDPA 选择了哪个后端，输出都应该和朴素实现一致。

        atol（绝对容差）：允许的最大绝对误差，|a - b| < atol
        rtol（相对容差）：允许的最大相对误差，|a - b| / |b| < rtol
        """
        # 生成随机 QKV（固定随机种子保证可复现）
        torch.manual_seed(42)
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        # 朴素实现（标准答案）
        out_naive = naive_attention(Q, K, V)

        # PyTorch SDPA（被测对象）
        out_sdpa = torch.nn.functional.scaled_dot_product_attention(Q, K, V)

        # 验证：两者输出应该非常接近
        # atol=1e-5 表示绝对误差不超过 0.00001
        # rtol=1e-4 表示相对误差不超过 0.01%
        torch.testing.assert_close(
            out_naive, out_sdpa,
            atol=1e-5, rtol=1e-4,
            msg=f"shape=({B},{H},{S},{D}): Naive vs SDPA 输出不一致",
        )

    @pytest.mark.parametrize("B,H,S,D", ATTENTION_SHAPES)
    def test_causal_mask_correctness(self, B, H, S, D):
        """
        测试：因果掩码是否正确生效

        因果掩码的含义：在自回归模型（如 GPT）中，
        第 i 个 token 只能看到 token 0, 1, ..., i，不能看到 i+1, i+2, ...

        验证方法：
          1. 用因果掩码计算 Attention
          2. 修改最后一个位置的 K 值（模拟"未来信息"被篡改）
          3. 重新计算 Attention
          4. 除了最后一个位置，其他位置的输出应该完全不变
             （因为它们根本"看不到"最后一个位置的 K）

        这是因果掩码最重要的性质：未来信息的变化不应该影响历史输出。
        """
        torch.manual_seed(42)
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        # 正常计算（有因果掩码）
        out_original = naive_attention(Q, K, V, causal=True)

        # 篡改最后一个位置的 K（模拟未来信息被修改）
        K_tampered = K.clone()
        K_tampered[:, :, -1, :] = 999.0  # 把最后一个位置改成极端值

        # 重新计算
        out_tampered = naive_attention(Q, K_tampered, V, causal=True)

        # 验证：除最后一个位置外，其他位置的输出应完全一致
        # 因为因果掩码阻止了它们看到最后一个位置
        torch.testing.assert_close(
            out_original[:, :, :-1, :],   # 前 S-1 个位置
            out_tampered[:, :, :-1, :],
            atol=1e-6, rtol=1e-5,
            msg=f"shape=({B},{H},{S},{D}): 因果掩码未正确阻止未来信息泄露",
        )

    @pytest.mark.parametrize("B,H,S,D", ATTENTION_SHAPES)
    def test_causal_naive_vs_sdpa(self, B, H, S, D):
        """
        测试：因果 Attention 的朴素实现 vs SDPA

        SDPA 也支持 is_causal=True 参数，本测试验证两者在因果模式下
        的输出是否一致。
        """
        torch.manual_seed(42)
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        out_naive = naive_attention(Q, K, V, causal=True)
        out_sdpa = torch.nn.functional.scaled_dot_product_attention(
            Q, K, V, is_causal=True
        )

        torch.testing.assert_close(
            out_naive, out_sdpa,
            atol=1e-5, rtol=1e-4,
            msg=f"shape=({B},{H},{S},{D}): 因果模式 Naive vs SDPA 不一致",
        )

    def test_attention_output_shape(self):
        """
        测试：输出形状是否正确

        Attention 的输出形状应该和 Q 完全一致：
        输入 Q: [B, H, S, D]  →  输出: [B, H, S, D]

        这是最基本的"冒烟测试"（smoke test），确保函数不会崩溃。
        """
        B, H, S, D = 2, 8, 64, 64
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)
        V = torch.randn(B, H, S, D)

        output = naive_attention(Q, K, V)
        assert output.shape == (B, H, S, D), \
            f"输出形状应为 {(B, H, S, D)}，实际为 {output.shape}"

    def test_attention_weights_sum_to_one(self):
        """
        测试：注意力权重是否归一化

        softmax 的输出应该是概率分布，即每行加起来 = 1.0。
        这是 Attention 机制的数学性质。

        注意：这里我们需要手动计算注意力权重来验证，
        因为 naive_attention 函数直接返回的是最终输出而非权重。
        """
        import math

        B, H, S, D = 1, 4, 32, 16
        Q = torch.randn(B, H, S, D)
        K = torch.randn(B, H, S, D)

        # 手动计算注意力权重
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(D)
        weights = torch.softmax(scores, dim=-1)

        # 每行的权重之和应该 ≈ 1.0
        row_sums = weights.sum(dim=-1)  # [B, H, S]
        torch.testing.assert_close(
            row_sums,
            torch.ones_like(row_sums),
            atol=1e-6, rtol=1e-5,
            msg="注意力权重每行之和应为 1.0",
        )


class TestSoftmaxStability:
    """
    Softmax 数值稳定性测试

    Softmax 是 Attention 中最容易出数值问题的环节：
    - 输入值太大 → exp() 溢出为 inf → 结果变成 NaN
    - 输入值太小 → exp() 下溢为 0 → 除法得到 0/0 = NaN

    PyTorch 内置的 torch.softmax() 使用了"减最大值"技巧来避免溢出。
    本测试验证这一点。
    """

    def test_naive_softmax_overflows(self):
        """
        测试：朴素 softmax 在大数值输入时会溢出

        这是一个"反面测试"——我们故意验证朴素实现有 bug（溢出），
        以此证明为什么需要数值稳定的实现。
        """
        # 大数值输入
        x = torch.tensor([1000.0, 1001.0, 1002.0])

        # 朴素实现：exp(1000) ≈ 无穷大 → 溢出
        result = naive_softmax(x)
        assert torch.isnan(result).any(), \
            "朴素 softmax 应该在大数值输入时产生 NaN（溢出）"

    def test_stable_softmax_no_overflow(self):
        """
        测试：数值稳定的 softmax 不会溢出

        减最大值技巧：
          softmax([1000, 1001, 1002])
        = softmax([1000-1002, 1001-1002, 1002-1002])  # 减去 max=1002
        = softmax([-2, -1, 0])
        = [0.09, 0.245, 0.665]

        数学上完全等价，但避免了 exp(1000) 的溢出。
        """
        x = torch.tensor([1000.0, 1001.0, 1002.0])

        result = stable_softmax(x)
        # 不应有 NaN
        assert not torch.isnan(result).any(), "稳定 softmax 不应产生 NaN"
        # 概率之和应为 1
        assert abs(result.sum().item() - 1.0) < 1e-6, "概率之和应为 1.0"

    def test_stable_matches_pytorch(self):
        """
        测试：我们的稳定 softmax 实现和 PyTorch 内置的 torch.softmax 一致
        """
        torch.manual_seed(42)
        x = torch.randn(3, 4, 5)

        ours = stable_softmax(x, dim=-1)
        pytorch = torch.softmax(x, dim=-1)

        torch.testing.assert_close(
            ours, pytorch,
            atol=1e-7, rtol=1e-6,
            msg="稳定 softmax 和 torch.softmax 不一致",
        )

    def test_temperature_extremes(self):
        """
        测试：temperature 参数的极端情况

        temperature 控制输出的"尖锐程度"：
        - temperature → 0：softmax 退化为 argmax（只有最大值位置为 1）
        - temperature → ∞：softmax 退化为均匀分布（所有位置相等）

        在推理引擎中，temperature 是用户可控参数，
        极端值不应该导致崩溃。
        """
        logits = torch.tensor([1.0, 3.0, 2.0])

        # 极低温度 → 近似 argmax
        probs_cold = torch.softmax(logits / 0.01, dim=-1)
        assert probs_cold.argmax() == 1, "最大值位置应该是 index 1"
        assert probs_cold[1] > 0.99, "极低温度下，最大值位置概率应接近 1"

        # 极高温度 → 近似均匀
        probs_hot = torch.softmax(logits / 1000.0, dim=-1)
        # 三个值应该都接近 1/3
        assert (probs_hot - 1 / 3).abs().max() < 0.01, \
            "极高温度下，概率应接近均匀分布"

        # 验证不会出现 NaN
        for temp in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
            result = torch.softmax(logits / temp, dim=-1)
            assert not torch.isnan(result).any(), f"temperature={temp} 时出现 NaN"
