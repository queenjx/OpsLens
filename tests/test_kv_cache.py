"""
KV Cache 一致性测试
====================

核心问题：KV Cache 是推理引擎最重要的优化之一，
但它改变了计算方式——从"每次重算所有"变成"只算新增部分"。
这个优化是否改变了最终的生成结果？

本测试验证：有 KV Cache 和没有 KV Cache，生成的 token 序列完全一致。

背景知识：
---------
在 Transformer 推理中，每生成一个新 token 都需要对所有之前的 token
计算 Attention。如果不做优化，计算量如下：

  生成第 1 个 token：计算 Attention(Q_0, K_0, V_0)
  生成第 2 个 token：计算 Attention(Q_1, [K_0, K_1], [V_0, V_1])  ← K_0, V_0 重复了！
  生成第 3 个 token：计算 Attention(Q_2, [K_0, K_1, K_2], [V_0, V_1, V_2])  ← 又重复了！
  ...
  生成第 N 个 token：重复计算前 N-1 个 token 的 K, V  ← O(N²) 计算量

KV Cache 优化：把之前算过的 K, V 缓存起来，只计算新 token 的 K, V：

  生成第 1 个 token：计算 K_0, V_0，缓存
  生成第 2 个 token：只算 K_1, V_1，从缓存取 K_0, V_0  ← 不重复！
  生成第 3 个 token：只算 K_2, V_2，从缓存取 K_0, K_1, V_0, V_1
  ...
  → O(N) 计算量

问题：缓存是否引入了数值误差？本测试回答这个问题。

运行方式：
    pytest tests/test_kv_cache.py -v
"""

import torch
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForCausalLM, AutoTokenizer


# ==================== Fixture（测试前置条件） ====================
# pytest fixture 是一种"测试准备工作"，
# scope="module" 表示整个文件只加载一次模型（避免重复加载浪费时间）

@pytest.fixture(scope="module")
def gpt2():
    """
    加载 GPT-2 模型和 tokenizer。

    GPT-2 虽然小（124M 参数），但它是一个完整的 Transformer 解码器，
    包含了所有核心算子：Attention、FFN、LayerNorm、Embedding。
    非常适合做算子级测试。

    local_files_only=True：不从网络下载，只用本地缓存。
    如果没有本地缓存，请先运行一次不带此参数的版本，或者用
    huggingface-cli download gpt2 下载。
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True)
    except OSError:
        # 本地没有缓存，尝试在线下载
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        model = AutoModelForCausalLM.from_pretrained("gpt2")

    model.eval()  # 切换到推理模式（关闭 dropout 等训练时行为）
    return model, tokenizer


class TestKVCacheConsistency:
    """
    KV Cache 一致性测试

    核心断言：有无 KV Cache 不应该改变生成结果。
    即：优化只影响速度，不影响正确性。
    """

    def test_with_vs_without_cache(self, gpt2):
        """
        测试：全量计算 vs KV Cache 增量计算，生成的 token 序列完全一致

        方法：
          方式 A（无 cache）：每次把完整的 token 序列送入模型重新计算
          方式 B（有 cache）：只送新 token，用 past_key_values 缓存历史 KV

        两种方式生成的 token 序列必须完全一致。
        """
        model, tokenizer = gpt2
        prompt = "The capital of France is"
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        num_new_tokens = 15

        # ===== 方式 A：无 KV Cache，每次全量重算 =====
        # 这是最慢但一定正确的方式
        tokens_no_cache = []
        current_ids = input_ids.clone()

        with torch.no_grad():
            for _ in range(num_new_tokens):
                # 每次都把完整序列送入模型
                # 例如：第 3 步时，current_ids = [prompt + token1 + token2]
                outputs = model(current_ids)

                # 取最后一个位置的 logits，选概率最高的 token
                next_token = outputs.logits[:, -1, :].argmax(dim=-1)
                tokens_no_cache.append(next_token.item())

                # 把新 token 拼到序列末尾
                current_ids = torch.cat(
                    [current_ids, next_token.unsqueeze(0)], dim=-1
                )

        # ===== 方式 B：有 KV Cache，增量计算 =====
        # 这是推理引擎实际使用的方式，只计算新 token
        tokens_with_cache = []
        past_key_values = None  # 首次没有缓存
        current_ids = input_ids.clone()

        with torch.no_grad():
            for step in range(num_new_tokens):
                # past_key_values 包含了之前所有 token 的 K, V
                # 首次调用时 past_key_values=None，模型会计算完整序列
                # 后续调用时只需送入新的 1 个 token
                outputs = model(
                    current_ids,
                    past_key_values=past_key_values,
                    use_cache=True,  # 告诉模型返回 KV Cache
                )

                # 保存 KV Cache 供下次使用
                past_key_values = outputs.past_key_values

                # 取最后一个位置的 logits
                next_token = outputs.logits[:, -1, :].argmax(dim=-1)
                tokens_with_cache.append(next_token.item())

                # 下次只需送入新 token（因为历史信息在 cache 里）
                current_ids = next_token.unsqueeze(0)

        # ===== 断言：两种方式生成的 token 完全一致 =====
        assert tokens_no_cache == tokens_with_cache, (
            f"KV Cache 改变了生成结果！\n"
            f"  无 cache: {tokens_no_cache}\n"
            f"  有 cache: {tokens_with_cache}\n"
            f"  无 cache 文本: {tokenizer.decode(tokens_no_cache)}\n"
            f"  有 cache 文本: {tokenizer.decode(tokens_with_cache)}"
        )

    def test_cache_logits_match(self, gpt2):
        """
        测试：不仅 token 一致，logits 数值也应该一致

        上一个测试只比较了 argmax 后的 token（离散值），
        本测试进一步比较 logits 本身（连续值），这是更严格的验证。

        如果 logits 有差异，即使 argmax 结果相同，也说明存在数值误差，
        可能在某些边界条件下导致不同的采样结果。
        """
        model, tokenizer = gpt2
        prompt = "Machine learning is"
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        num_new_tokens = 10

        with torch.no_grad():
            # 方式 A：全量计算，收集每步的 logits
            logits_no_cache = []
            current_ids = input_ids.clone()
            for _ in range(num_new_tokens):
                outputs = model(current_ids)
                last_logits = outputs.logits[:, -1, :]
                logits_no_cache.append(last_logits.clone())
                next_token = last_logits.argmax(dim=-1)
                current_ids = torch.cat(
                    [current_ids, next_token.unsqueeze(0)], dim=-1
                )

            # 方式 B：KV Cache 增量计算
            logits_with_cache = []
            past = None
            current_ids = input_ids.clone()
            for _ in range(num_new_tokens):
                outputs = model(current_ids, past_key_values=past, use_cache=True)
                past = outputs.past_key_values
                last_logits = outputs.logits[:, -1, :]
                logits_with_cache.append(last_logits.clone())
                next_token = last_logits.argmax(dim=-1)
                current_ids = next_token.unsqueeze(0)

        # 逐步比较 logits
        for i, (l_no, l_yes) in enumerate(zip(logits_no_cache, logits_with_cache)):
            torch.testing.assert_close(
                l_no, l_yes,
                atol=1e-4, rtol=1e-3,
                msg=f"第 {i+1} 步的 logits 不一致（KV Cache vs 全量计算）",
            )

    @pytest.mark.parametrize("prompt", [
        "Hello world",
        "The quick brown fox jumps over the lazy dog",
        "In the beginning",
        "import torch",  # 代码风格的输入
        "1 + 1 =",       # 数学风格的输入
    ])
    def test_different_prompts(self, gpt2, prompt):
        """
        测试：不同风格的 prompt 下 KV Cache 一致性是否都成立

        不同的 prompt 会产生不同的 token 分布和注意力模式，
        可能触发不同的边界条件。
        """
        model, tokenizer = gpt2
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        num_new_tokens = 10

        with torch.no_grad():
            # 无 cache
            tokens_a = []
            cur = input_ids.clone()
            for _ in range(num_new_tokens):
                out = model(cur)
                t = out.logits[:, -1, :].argmax(-1).item()
                tokens_a.append(t)
                cur = torch.cat([cur, torch.tensor([[t]])], dim=-1)

            # 有 cache
            tokens_b = []
            past = None
            cur = input_ids.clone()
            for _ in range(num_new_tokens):
                out = model(cur, past_key_values=past, use_cache=True)
                past = out.past_key_values
                t = out.logits[:, -1, :].argmax(-1).item()
                tokens_b.append(t)
                cur = torch.tensor([[t]])

        assert tokens_a == tokens_b, (
            f"prompt='{prompt}' 下 KV Cache 结果不一致！\n"
            f"  无 cache: {tokenizer.decode(tokens_a)}\n"
            f"  有 cache: {tokenizer.decode(tokens_b)}"
        )


class TestKVCacheStructure:
    """
    KV Cache 结构测试

    验证 KV Cache 的形状、内容是否符合预期。
    这有助于理解 KV Cache 的内部结构。
    """

    def test_cache_shape(self, gpt2):
        """
        测试：KV Cache 的形状是否正确

        GPT-2 有 12 层 Transformer，每层有 12 个注意力头，head_dim=64。
        KV Cache 的结构：
          past_key_values = (
            (key_layer0, value_layer0),     # 第 0 层
            (key_layer1, value_layer1),     # 第 1 层
            ...
            (key_layer11, value_layer11),   # 第 11 层
          )

        每个 key/value 的形状：[batch, heads, seq_len, head_dim]
        """
        model, tokenizer = gpt2
        prompt = "Hello"
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        seq_len = input_ids.shape[1]

        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)

        past = outputs.past_key_values

        # 兼容新版 transformers（DynamicCache）和旧版（tuple）
        # 新版 DynamicCache: past.layers[i].keys / .values
        # 旧版: past[i] = (key_tensor, value_tensor)
        num_layers = len(past)

        def get_kv(cache, layer_idx):
            """从 cache 中取第 layer_idx 层的 key 和 value"""
            if hasattr(cache, 'layers'):
                return cache.layers[layer_idx].keys, cache.layers[layer_idx].values
            return cache[layer_idx][0], cache[layer_idx][1]

        # GPT-2 有 12 层
        assert num_layers == 12, f"GPT-2 应有 12 层 KV Cache，实际 {num_layers} 层"

        for i in range(num_layers):
            key, value = get_kv(past, i)

            # key 和 value 的形状应该一致
            assert key.shape == value.shape, \
                f"第 {i} 层: key 形状 {key.shape} != value 形状 {value.shape}"

            # 形状应为 [batch=1, heads=12, seq_len, head_dim=64]
            assert key.shape[0] == 1, f"batch 应为 1"
            assert key.shape[1] == 12, f"heads 应为 12（GPT-2 配置）"
            assert key.shape[2] == seq_len, \
                f"第 {i} 层: cache seq_len={key.shape[2]} != input seq_len={seq_len}"
            assert key.shape[3] == 64, f"head_dim 应为 64（GPT-2 配置）"

    def test_cache_grows_with_tokens(self, gpt2):
        """
        测试：KV Cache 的 seq_len 维度应该随生成的 token 数量线性增长

        每生成一个新 token，cache 的 seq_len 应该 +1。
        """
        model, tokenizer = gpt2
        prompt = "Test"
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        initial_len = input_ids.shape[1]

        with torch.no_grad():
            # 第 1 步：prefill
            out = model(input_ids, use_cache=True)
            past = out.past_key_values
            # 兼容 DynamicCache 和 tuple 两种格式
            def get_cache_seq_len(cache):
                if hasattr(cache, 'get_seq_length'):
                    return cache.get_seq_length()
                return cache[0][0].shape[2]

            cache_len_after_prefill = get_cache_seq_len(past)
            assert cache_len_after_prefill == initial_len, \
                f"prefill 后 cache 长度应为 {initial_len}，实际 {cache_len_after_prefill}"

            # 生成 5 个 token，每步 cache 长度 +1
            cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
            for step in range(5):
                out = model(cur, past_key_values=past, use_cache=True)
                past = out.past_key_values
                expected_len = initial_len + step + 1
                actual_len = get_cache_seq_len(past)
                assert actual_len == expected_len, (
                    f"第 {step+1} 步: cache 长度应为 {expected_len}，"
                    f"实际 {actual_len}"
                )
                cur = out.logits[:, -1, :].argmax(-1, keepdim=True)
