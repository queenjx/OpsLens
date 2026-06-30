"""
推理引擎端到端性能对比
=======================

本脚本通过 OpenAI 兼容 API 对比不同推理引擎的端到端性能。

测试对象（三选其一或全部）：
  1. vLLM   — 最流行的开源推理引擎，使用 PagedAttention 管理 KV Cache
  2. SGLang — 高性能推理引擎，使用 RadixAttention 做更激进的 KV Cache 复用
  3. TensorRT-LLM — NVIDIA 官方推理引擎，离线编译优化，性能最高

为什么走 API 而不是提取算子？
----------------------------
  1. 推理引擎的算子深度耦合在框架内部，无法单独提取测试
  2. 端到端测试才是用户真正感知的性能
  3. 所有主流引擎都兼容 OpenAI API，可以用同一套代码测试
  4. 端到端性能 = 算子性能 + 调度性能 + 内存管理 + 网络开销

测试指标：
---------
  - TTFT (Time To First Token): 首 token 延迟
    → 用户感知的"响应速度"，越小越好
    → 主要取决于 prefill 阶段的速度

  - E2E Latency (End-to-End): 整个请求的延迟
    → 从发送请求到收到完整回复的时间
    → = TTFT + decode 时间

  - Throughput (tokens/s): 吞吐量
    → 单位时间内生成的 token 数量
    → 越高越好，体现引擎的"产能"

  - QPS (Queries Per Second): 每秒处理的请求数
    → 越高越好，体现引擎的并发处理能力

使用方式：
---------
  1. 先启动一个推理引擎（如 vLLM）:
     python -m vllm.entrypoints.openai.api_server \\
         --model /path/to/model --port 8000

  2. 运行本脚本:
     python bench/bench_engines.py --url http://localhost:8000 --model model_name -n 50

  3. 停止引擎，启动下一个，重复步骤 1-2

  4. 最后脚本会输出各引擎的对比表格（如果有多组结果）

流式 vs 非流式：
  - 非流式（stream=False）：一次性返回完整结果，只能测 E2E
  - 流式（stream=True）：逐 token 返回，可以测真实的 TTFT
  本脚本同时支持两种模式，默认使用流式以获取 TTFT。
"""

import argparse
import json
import os
import statistics
import sys
import time

import requests


# ==================== 测试 Prompt 集 ====================
# 不同长度和类型的 prompt，模拟真实使用场景
# 每个 prompt 的 "type" 标记其特征，便于分析不同输入对性能的影响
TEST_PROMPTS = [
    {
        "type": "短问答",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Answer concisely."},
            {"role": "user", "content": "What is 1+1?"},
        ],
    },
    {
        "type": "知识问答",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Explain how a CPU executes instructions, "
                                         "including fetch, decode, execute, and writeback stages."},
        ],
    },
    {
        "type": "代码生成",
        "messages": [
            {"role": "system", "content": "You are a Python expert."},
            {"role": "user", "content": "Write a Python function that implements binary search "
                                         "on a sorted list. Include docstring and type hints."},
        ],
    },
    {
        "type": "长输入",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Summarize the following: " +
                                         "Machine learning is a subset of artificial intelligence. " * 20 +
                                         "Please give a brief summary."},
        ],
    },
    {
        "type": "数学推理",
        "messages": [
            {"role": "system", "content": "You are a math tutor. Show your work step by step."},
            {"role": "user", "content": "A train travels 120km in 2 hours. It then speeds up and "
                                         "travels 180km in 2 hours. What is the average speed for "
                                         "the entire trip?"},
        ],
    },
    {
        "type": "创意写作",
        "messages": [
            {"role": "system", "content": "You are a creative writer."},
            {"role": "user", "content": "Write a short story (3-4 sentences) about a robot "
                                         "learning to paint."},
        ],
    },
]


def check_health(base_url: str) -> bool:
    """
    检查推理引擎是否在线

    尝试两个常见的健康检查端点：
    - /v1/models（所有 OpenAI 兼容引擎都支持）
    - /v1/health/ready（部分引擎支持）

    返回:
        True 如果引擎在线，False 否则
    """
    for endpoint in ["/v1/models", "/v1/health/ready", "/health"]:
        try:
            r = requests.get(f"{base_url}{endpoint}", timeout=5)
            if r.status_code == 200:
                return True
        except requests.exceptions.ConnectionError:
            continue
    return False


def get_model_name(base_url: str) -> str:
    """
    自动获取引擎加载的模型名称

    通过 /v1/models 接口查询引擎实际使用的模型 ID。
    不同引擎返回的 model ID 格式不同：
    - vLLM: 通常是模型路径，如 "/root/models/Qwen2.5-7B"
    - SGLang: 通常是模型名，如 "Qwen/Qwen2.5-7B-Instruct"
    - TensorRT-LLM: 可能是编译后的名称

    返回:
        模型名称字符串，如果查询失败返回空字符串
    """
    try:
        r = requests.get(f"{base_url}/v1/models", timeout=5)
        data = r.json()
        if "data" in data and len(data["data"]) > 0:
            return data["data"][0]["id"]
    except Exception:
        pass
    return ""


def bench_single_request(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 128,
    stream: bool = True,
) -> dict:
    """
    发送单个请求并计时

    参数:
        base_url:   引擎 API 地址，如 "http://localhost:8000"
        model:      模型名称（从 /v1/models 获取）
        messages:   对话消息列表
        max_tokens: 最大生成 token 数
        stream:     是否使用流式模式

    返回:
        字典包含：
        - ttft_ms: 首 token 延迟（仅流式有效）
        - e2e_ms: 端到端延迟
        - prompt_tokens: 输入 token 数
        - completion_tokens: 输出 token 数
        - success: 是否成功
        - error: 错误信息（如有）

    流式 vs 非流式的区别：
    ─────────────────────
    非流式：
      客户端 ──请求──> 引擎 ──────────等待──────────> 一次性返回完整结果
      只能测 E2E = 从请求发出到完整结果返回的时间

    流式：
      客户端 ──请求──> 引擎 ──首token──> ──token──> ──token──> ... ──[DONE]──>
      TTFT = 从请求发出到收到第一个 token 的时间
      E2E  = 从请求发出到收到 [DONE] 的时间
    """
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,       # temperature=0 保证确定性输出（方便复现）
        "stream": stream,
    }

    result = {
        "ttft_ms": 0,
        "e2e_ms": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "success": False,
        "error": "",
    }

    try:
        req_start = time.perf_counter()

        if stream:
            # ===== 流式请求 =====
            # stream=True 让 requests 库不等待完整响应，而是逐块读取
            r = requests.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                stream=True,   # HTTP 层面的流式
                timeout=120,
            )

            first_token_received = False
            completion_tokens = 0

            # 逐行读取 SSE (Server-Sent Events) 流
            # SSE 格式：每行以 "data: " 开头，内容是 JSON
            # 最后一行是 "data: [DONE]" 表示结束
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue

                data_str = line[len("data: "):]  # 去掉 "data: " 前缀

                if data_str.strip() == "[DONE]":
                    # 流结束
                    break

                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {})
                    content = delta.get("content", "")

                    if content and not first_token_received:
                        # 收到第一个有内容的 token → 记录 TTFT
                        result["ttft_ms"] = (time.perf_counter() - req_start) * 1000
                        first_token_received = True

                    if content:
                        completion_tokens += 1
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue

            result["e2e_ms"] = (time.perf_counter() - req_start) * 1000
            result["completion_tokens"] = completion_tokens
            result["success"] = r.status_code == 200

        else:
            # ===== 非流式请求 =====
            r = requests.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                timeout=120,
            )

            result["e2e_ms"] = (time.perf_counter() - req_start) * 1000
            result["ttft_ms"] = result["e2e_ms"]  # 非流式下 TTFT ≈ E2E

            if r.status_code == 200:
                data = r.json()
                usage = data.get("usage", {})
                result["prompt_tokens"] = usage.get("prompt_tokens", 0)
                result["completion_tokens"] = usage.get("completion_tokens", 0)
                result["success"] = True
            else:
                result["error"] = f"HTTP {r.status_code}: {r.text[:200]}"

    except requests.exceptions.Timeout:
        result["e2e_ms"] = (time.perf_counter() - req_start) * 1000
        result["error"] = "请求超时 (120s)"
    except requests.exceptions.ConnectionError:
        result["error"] = "连接失败，引擎可能未启动"
    except Exception as e:
        result["e2e_ms"] = (time.perf_counter() - req_start) * 1000
        result["error"] = str(e)

    return result


def percentile(data: list[float], p: int) -> float:
    """
    计算百分位数

    参数:
        data: 数值列表
        p: 百分位（0-100），如 p=90 表示 P90

    返回:
        第 p 百分位的值

    P50 = 中位数：一半请求比这个快
    P90：90% 的请求比这个快（反映长尾延迟）
    P99：99% 的请求比这个快（极端情况）
    """
    if not data:
        return 0
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * p / 100)
    idx = min(idx, len(sorted_data) - 1)
    return sorted_data[idx]


def run_benchmark(
    base_url: str,
    model: str,
    num_requests: int = 50,
    max_tokens: int = 128,
    stream: bool = True,
    engine_name: str = "unknown",
) -> dict:
    """
    运行完整的压测流程

    参数:
        base_url:     引擎 API 地址
        model:        模型名称
        num_requests: 总请求数
        max_tokens:   每个请求最大生成 token 数
        stream:       是否使用流式
        engine_name:  引擎名称（用于报告）

    返回:
        包含所有统计指标的字典
    """
    print(f"\n{'=' * 70}")
    print(f"压测引擎: {engine_name}")
    print(f"  API 地址:    {base_url}")
    print(f"  模型:        {model}")
    print(f"  请求数:      {num_requests}")
    print(f"  最大 token:  {max_tokens}")
    print(f"  流式:        {stream}")
    print(f"{'=' * 70}")

    results = []
    total_start = time.perf_counter()

    for i in range(num_requests):
        # 轮流使用不同的 prompt（取模循环）
        prompt = TEST_PROMPTS[i % len(TEST_PROMPTS)]

        result = bench_single_request(
            base_url=base_url,
            model=model,
            messages=prompt["messages"],
            max_tokens=max_tokens,
            stream=stream,
        )
        result["prompt_type"] = prompt["type"]
        results.append(result)

        # 每 10 个请求打印一次进度
        if (i + 1) % 10 == 0:
            success_count = sum(1 for r in results if r["success"])
            print(f"  进度: {i+1}/{num_requests}  成功: {success_count}")

    total_time = time.perf_counter() - total_start

    # ===== 统计分析 =====
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    if not successful:
        print("\n  ❌ 所有请求都失败了！")
        if failed:
            print(f"  错误示例: {failed[0]['error']}")
        return {"engine": engine_name, "success": 0}

    # 收集指标
    ttft_list = [r["ttft_ms"] for r in successful if r["ttft_ms"] > 0]
    e2e_list = [r["e2e_ms"] for r in successful]
    total_prompt_tokens = sum(r["prompt_tokens"] for r in successful)
    total_completion_tokens = sum(r["completion_tokens"] for r in successful)

    # ===== 打印报告 =====
    print(f"\n--- 测试报告: {engine_name} ---")
    print(f"  总请求:  {len(results)}")
    print(f"  成功:    {len(successful)}, 失败: {len(failed)}")
    print(f"  总耗时:  {total_time:.2f}s")

    if total_completion_tokens > 0:
        throughput = total_completion_tokens / total_time
        qps = len(successful) / total_time
        print(f"\n  吞吐量:  {throughput:.1f} tokens/s")
        print(f"  QPS:     {qps:.2f}")

    if ttft_list:
        print(f"\n  TTFT (首 token 延迟):")
        print(f"    Avg:  {statistics.mean(ttft_list):>8.2f} ms")
        print(f"    P50:  {percentile(ttft_list, 50):>8.2f} ms")
        print(f"    P90:  {percentile(ttft_list, 90):>8.2f} ms")
        print(f"    P99:  {percentile(ttft_list, 99):>8.2f} ms")

    if e2e_list:
        print(f"\n  E2E 延迟:")
        print(f"    Avg:  {statistics.mean(e2e_list):>8.2f} ms")
        print(f"    P50:  {percentile(e2e_list, 50):>8.2f} ms")
        print(f"    P90:  {percentile(e2e_list, 90):>8.2f} ms")
        print(f"    P99:  {percentile(e2e_list, 99):>8.2f} ms")

    # 按 prompt 类型分析
    print(f"\n  按 prompt 类型分析:")
    for prompt_info in TEST_PROMPTS:
        ptype = prompt_info["type"]
        type_results = [r for r in successful if r.get("prompt_type") == ptype]
        if type_results:
            type_e2e = [r["e2e_ms"] for r in type_results]
            print(f"    {ptype:<12} "
                  f"Avg E2E={statistics.mean(type_e2e):>8.1f}ms  "
                  f"n={len(type_results)}")

    # 返回汇总数据
    summary = {
        "engine": engine_name,
        "success": len(successful),
        "failed": len(failed),
        "total_time_s": total_time,
        "throughput_tps": total_completion_tokens / total_time if total_completion_tokens else 0,
        "qps": len(successful) / total_time,
        "ttft_avg_ms": statistics.mean(ttft_list) if ttft_list else 0,
        "ttft_p50_ms": percentile(ttft_list, 50) if ttft_list else 0,
        "ttft_p90_ms": percentile(ttft_list, 90) if ttft_list else 0,
        "e2e_avg_ms": statistics.mean(e2e_list),
        "e2e_p50_ms": percentile(e2e_list, 50),
        "e2e_p90_ms": percentile(e2e_list, 90),
    }

    # 保存结果到文件
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)
    result_file = os.path.join(results_dir, f"{engine_name}_results.json")
    with open(result_file, "w") as f:
        json.dump({"summary": summary, "raw_results": results}, f, indent=2)
    print(f"\n  结果已保存到: {result_file}")

    return summary


def compare_results(result_files: list[str]):
    """
    对比多个引擎的测试结果

    参数:
        result_files: 结果文件路径列表

    输出:
        格式化的对比表格
    """
    summaries = []
    for f in result_files:
        if os.path.exists(f):
            with open(f) as fp:
                data = json.load(fp)
                summaries.append(data["summary"])

    if len(summaries) < 2:
        print("需要至少 2 个引擎的结果才能对比")
        return

    print(f"\n{'=' * 80}")
    print("引擎性能对比")
    print(f"{'=' * 80}")

    # 表头
    engines = [s["engine"] for s in summaries]
    header = f"  {'指标':<20}" + "".join(f"{e:>15}" for e in engines)
    print(header)
    print(f"  {'─' * (20 + 15 * len(engines))}")

    # 各指标
    metrics = [
        ("成功率", lambda s: f"{s['success']}/{s['success']+s['failed']}"),
        ("吞吐量 (tok/s)", lambda s: f"{s['throughput_tps']:.1f}"),
        ("QPS", lambda s: f"{s['qps']:.2f}"),
        ("TTFT Avg (ms)", lambda s: f"{s['ttft_avg_ms']:.1f}"),
        ("TTFT P50 (ms)", lambda s: f"{s['ttft_p50_ms']:.1f}"),
        ("TTFT P90 (ms)", lambda s: f"{s['ttft_p90_ms']:.1f}"),
        ("E2E Avg (ms)", lambda s: f"{s['e2e_avg_ms']:.1f}"),
        ("E2E P50 (ms)", lambda s: f"{s['e2e_p50_ms']:.1f}"),
        ("E2E P90 (ms)", lambda s: f"{s['e2e_p90_ms']:.1f}"),
    ]

    for name, fn in metrics:
        row = f"  {name:<20}" + "".join(f"{fn(s):>15}" for s in summaries)
        print(row)

    # 找出最优引擎
    print(f"\n  {'─' * (20 + 15 * len(engines))}")
    best_tp = max(summaries, key=lambda s: s["throughput_tps"])
    best_ttft = min(summaries, key=lambda s: s["ttft_avg_ms"] if s["ttft_avg_ms"] > 0 else float("inf"))
    print(f"  🏆 吞吐量最高:  {best_tp['engine']} ({best_tp['throughput_tps']:.1f} tok/s)")
    print(f"  🏆 TTFT 最低:   {best_ttft['engine']} ({best_ttft['ttft_avg_ms']:.1f} ms)")


def main():
    """
    主函数：解析命令行参数并运行压测

    使用示例：
      # 压测 vLLM
      python bench/bench_engines.py --url http://localhost:8000 --engine vLLM -n 50

      # 压测 SGLang（指定模型名）
      python bench/bench_engines.py --url http://localhost:8000 --engine SGLang \\
          --model Qwen/Qwen2.5-7B-Instruct -n 50

      # 对比已有结果
      python bench/bench_engines.py --compare
    """
    parser = argparse.ArgumentParser(
        description="推理引擎端到端性能对比工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 压测 vLLM
  python bench/bench_engines.py --url http://localhost:8000 --engine vLLM -n 50

  # 对比多个引擎的结果
  python bench/bench_engines.py --compare
        """,
    )

    parser.add_argument(
        "--url", type=str, default="http://localhost:8000",
        help="引擎 API 地址 (默认: http://localhost:8000)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="模型名称，不指定则自动从 /v1/models 获取",
    )
    parser.add_argument(
        "--engine", type=str, default="unknown",
        help="引擎名称，用于标记结果 (如: vLLM, SGLang, TensorRT-LLM)",
    )
    parser.add_argument(
        "-n", type=int, default=50,
        help="请求数 (默认: 50)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=128,
        help="每个请求最大生成 token 数 (默认: 128)",
    )
    parser.add_argument(
        "--no-stream", action="store_true",
        help="禁用流式模式（默认启用流式以测量 TTFT）",
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="对比已有结果（不运行新的压测）",
    )

    args = parser.parse_args()

    # 对比模式
    if args.compare:
        results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
        if os.path.exists(results_dir):
            files = [
                os.path.join(results_dir, f)
                for f in os.listdir(results_dir)
                if f.endswith("_results.json")
            ]
            if files:
                compare_results(files)
                return
        print("未找到结果文件，请先运行压测")
        return

    # 健康检查
    print(f"检查引擎: {args.url} ...")
    if not check_health(args.url):
        print(f"❌ 引擎未响应: {args.url}")
        print("请确认引擎已启动，例如：")
        print("  python -m vllm.entrypoints.openai.api_server --model <model> --port 8000")
        return

    print("✅ 引擎在线")

    # 自动获取模型名
    model = args.model or get_model_name(args.url)
    if not model:
        print("❌ 无法获取模型名称，请用 --model 参数指定")
        return

    # 运行压测
    run_benchmark(
        base_url=args.url,
        model=model,
        num_requests=args.n,
        max_tokens=args.max_tokens,
        stream=not args.no_stream,
        engine_name=args.engine,
    )


if __name__ == "__main__":
    main()
