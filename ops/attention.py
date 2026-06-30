"""
朴素 Attention 参考实现（Baseline）
===================================

这个文件实现了最基础的 Scaled Dot-Product Attention，
不做任何性能优化，只追求数学上的正确性。

作用：作为"标准答案"，用来验证 PyTorch SDPA、FlashAttention
等优化算子的输出是否正确。

Attention 公式：
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

其中：
    Q (Query):  查询矩阵，形状 [batch, heads, seq_len, head_dim]
    K (Key):    键矩阵，  形状 [batch, heads, seq_len, head_dim]
    V (Value):  值矩阵，  形状 [batch, heads, seq_len, head_dim]
    d_k:        head_dim，即每个注意力头的维度

为什么要除以 sqrt(d_k)？
    当 head_dim 很大时，Q @ K^T 的结果数值会很大，
    导致 softmax 输出趋近 one-hot（梯度消失）。
    除以 sqrt(d_k) 起到缩放作用，使 softmax 输出更平滑。
"""

import torch
import math


def naive_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    causal: bool = False,
) -> torch.Tensor:
    """
    朴素的 Scaled Dot-Product Attention 实现。

    参数:
        Q: Query 张量, 形状 [batch, heads, seq_len, head_dim]
        K: Key 张量,   形状 [batch, heads, seq_len, head_dim]
        V: Value 张量, 形状 [batch, heads, seq_len, head_dim]
        causal: 是否启用因果掩码（causal mask）。
                在自回归生成（如 GPT）中，每个 token 只能看到它之前的 token，
                不能"偷看"未来的 token。causal mask 就是实现这个约束的。

    返回:
        输出张量, 形状 [batch, heads, seq_len, head_dim]

    计算步骤:
        1. Q @ K^T → 注意力分数矩阵 [batch, heads, seq_len, seq_len]
        2. / sqrt(d_k) → 缩放
        3. (可选) 应用因果掩码，把未来位置设为 -inf
        4. softmax → 注意力权重（每行加起来 = 1）
        5. 权重 @ V → 加权求和得到输出
    """
    # head_dim，即每个注意力头的维度
    d_k = Q.shape[-1]

    # ===== 第 1 步：计算注意力分数 =====
    # Q: [B, H, S, D]  K^T: [B, H, D, S]  →  scores: [B, H, S, S]
    # scores[i][j] 表示第 i 个 token 对第 j 个 token 的"关注程度"
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # ===== 第 2 步（可选）：应用因果掩码 =====
    if causal:
        # 创建上三角矩阵（对角线以上为 True）
        # 例如 seq_len=4 时：
        #   [[False, True,  True,  True ],    token 0 只能看 token 0
        #    [False, False, True,  True ],    token 1 能看 token 0, 1
        #    [False, False, False, True ],    token 2 能看 token 0, 1, 2
        #    [False, False, False, False]]    token 3 能看所有
        S = scores.shape[-1]
        mask = torch.triu(
            torch.ones(S, S, device=scores.device, dtype=torch.bool),
            diagonal=1,  # diagonal=1 表示主对角线以上
        )
        # 将掩码位置的分数设为负无穷，这样 softmax 后这些位置的权重趋近 0
        scores = scores.masked_fill(mask, float("-inf"))

    # ===== 第 3 步：Softmax 归一化 =====
    # 将分数转换为概率分布（每行加起来 = 1.0）
    # dim=-1 表示在最后一个维度（seq_len 维度）上做归一化
    attn_weights = torch.softmax(scores, dim=-1)

    # ===== 第 4 步：加权求和 =====
    # attn_weights: [B, H, S, S]  V: [B, H, S, D]  →  output: [B, H, S, D]
    # 每个 token 的输出 = 所有 token 的 V 向量的加权平均
    output = torch.matmul(attn_weights, V)

    return output


def naive_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    朴素的 Softmax 实现（数值不稳定版本）。

    用于演示为什么需要"数值稳定"的 softmax。

    问题：当 x 中有很大的值时，exp(x) 会溢出为 inf，
    导致 inf / inf = NaN。

    例如: x = [1000, 1001, 1002]
          exp(x) = [inf, inf, inf]  → 溢出！
          inf / (inf + inf + inf) = NaN

    参数:
        x: 输入张量
        dim: 在哪个维度上做归一化

    返回:
        softmax 结果（可能包含 NaN）
    """
    exp_x = torch.exp(x)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    数值稳定的 Softmax 实现。

    技巧：先减去最大值，再计算 exp。
    数学上等价（因为 softmax(x) = softmax(x - c) 对任意常数 c），
    但避免了溢出。

    例如: x = [1000, 1001, 1002]
          x - max = [-2, -1, 0]
          exp(x - max) = [0.135, 0.368, 1.0]  → 不会溢出！
          归一化 → [0.09, 0.245, 0.665]

    这就是 PyTorch 内部 torch.softmax() 的实现方式。

    参数:
        x: 输入张量
        dim: 在哪个维度上做归一化

    返回:
        softmax 结果（数值稳定，不会有 NaN）
    """
    # 减去最大值防止溢出（数学上不影响结果）
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)
