# OpsLens — LLM 算子测试与推理引擎性能对比框架

对 LLM 推理中的核心算子做**正确性验证**和**性能基准测试**，并提供主流推理引擎的端到端性能对比工具。

## 项目动机

推理引擎（vLLM、SGLang、TensorRT-LLM）使用了大量优化算子来加速推理：
FlashAttention、PagedAttention、低精度计算（FP16/BF16/INT8）、KV Cache 等。
这些优化是否改变了计算结果？精度损失有多大？性能提升有多少？

OpsLens 回答这些问题：

- **微观层（算子级）**：验证优化算子的正确性和精度
- **宏观层（引擎级）**：对比主流推理引擎的端到端性能

## 项目结构

```
OpsLens/
├── ops/
│   └── attention.py           # 朴素 Attention 参考实现（正确性基线）
├── tests/
│   ├── test_correctness.py    # Attention 算子正确性测试
│   ├── test_kv_cache.py       # KV Cache 一致性测试
│   └── test_precision.py      # FP32 vs FP16 vs BF16 精度分析
├── bench/
│   ├── bench_attention.py     # Attention 算子性能基准
│   └── bench_engines.py       # 推理引擎端到端对比（vLLM / SGLang / TensorRT-LLM）
├── results/                   # 测试结果输出目录
├── requirements.txt
└── README.md
```

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 1. 运行正确性测试（本地 CPU 即可）

```bash
# 运行全部测试
pytest tests/ -v

# 只运行 Attention 正确性测试
pytest tests/test_correctness.py -v

# 只运行 KV Cache 测试
pytest tests/test_kv_cache.py -v

# 运行精度测试（带输出）
pytest tests/test_precision.py -v -s
```

### 2. 运行性能基准（建议 GPU）

```bash
# Attention 算子 + GEMM + KV Cache 性能基准
python bench/bench_attention.py
```

### 3. 推理引擎端到端对比（需要 GPU + 推理引擎）

```bash
# ---- 1) vLLM ----
# 最流行的开源推理引擎，使用 PagedAttention 管理 KV Cache
# 安装: pip install vllm
python -m vllm.entrypoints.openai.api_server \
    --model /path/to/model --port 8000 &
python bench/bench_engines.py --url http://localhost:8000 --engine vLLM -n 50
pkill -f vllm   # 压测完毕后停止

# ---- 2) SGLang ----
# 高性能推理引擎，使用 RadixAttention 做前缀级 KV Cache 复用
# 安装: pip install sglang[all]
python -m sglang.launch_server \
    --model-path /path/to/model --port 8000 &
python bench/bench_engines.py --url http://localhost:8000 --engine SGLang -n 50
pkill -f sglang

# ---- 3) TensorRT-LLM ----
# NVIDIA 官方推理引擎，需要先离线编译模型，然后通过 Triton Server 提供 API
# 安装: https://github.com/NVIDIA/TensorRT-LLM
#
# 步骤 A: 编译模型（离线，只需一次）
#   python convert_checkpoint.py --model_dir /path/to/model --output_dir ./ckpt
#   trtllm-build --checkpoint_dir ./ckpt --output_dir ./engine --gemm_plugin float16
#
# 步骤 B: 启动 Triton 推理服务器
#   python scripts/launch_triton_server.py \
#       --model_repo /path/to/triton_repo --world_size 1 --http_port 8000
#
# 步骤 C: 压测（API 格式与 vLLM/SGLang 相同）
python bench/bench_engines.py --url http://localhost:8000 --engine TensorRT-LLM -n 50

# ---- 4) 对比所有结果 ----
python bench/bench_engines.py --compare
```

**三大引擎核心差异：**

| 特性 | vLLM | SGLang | TensorRT-LLM |
|:--|:--|:--|:--|
| KV Cache 管理 | PagedAttention（页式管理） | RadixAttention（前缀树复用） | 预分配 + 分块 |
| 模型加载 | 动态加载权重 | 动态加载权重 | 需离线编译为 TRT 引擎 |
| 部署复杂度 | ⭐ 低（pip install） | ⭐ 低（pip install） | ⭐⭐⭐ 高（编译+Triton） |
| 适用场景 | 通用在线服务 | 多轮对话 / 共享前缀 | 极致性能 / 生产环境 |
| 量化支持 | AWQ, GPTQ, FP8 | AWQ, GPTQ, FP8 | INT8, INT4, FP8（最丰富） |

## 测试覆盖

### 正确性测试

| 测试项 | 验证内容 | 方法 |
|:--|:--|:--|
| Naive vs SDPA | 朴素实现与 PyTorch 优化实现输出一致性 | 参数化测试，6 种输入形状 |
| 因果掩码 | 未来 token 不影响历史输出 | 篡改未来 K 值，验证历史输出不变 |
| KV Cache 一致性 | 有无 KV Cache 生成 token 完全相同 | 两种计算方式对比 |
| KV Cache Logits | 不仅 token 相同，logits 数值也一致 | 逐步 logits 对比 |
| KV Cache 结构 | cache 形状和增长方式正确 | 检查张量维度 |
| Softmax 数值稳定性 | 大数值输入不产生 NaN | 朴素 vs 稳定实现 |
| Temperature 极端值 | 极端 temperature 不崩溃 | 边界值测试 |

### 精度测试

| 测试项 | 验证内容 |
|:--|:--|
| FP16 Attention 误差 | 平均相对误差 < 1%，最大 < 10% |
| BF16 Attention 误差 | 平均相对误差 < 5%，最大 < 20% |
| FP16 vs BF16 对比 | BF16 精度低于 FP16（尾数位更少） |
| 序列长度 vs 误差趋势 | 长序列下精度误差增长（累积效应） |
| GEMM 精度 | 不同矩阵大小的 FP16 矩阵乘法误差 |

### 性能基准

| 测试项 | 对比内容 |
|:--|:--|
| Attention 实现对比 | Naive vs SDPA vs FlashAttention |
| GEMM 精度对比 | FP32 vs FP16 vs BF16 速度差异 |
| KV Cache 加速比 | 全量 Prefill vs 增量 Decode |
| 推理引擎对比 | vLLM vs SGLang vs TensorRT-LLM |

## 环境要求

- **正确性测试**: Python 3.10+, PyTorch 2.1+, CPU 即可
- **性能基准**: NVIDIA GPU (建议 A100/A10/L40)
- **引擎对比**: 云 GPU + vLLM/SGLang/TensorRT-LLM

## License

MIT
