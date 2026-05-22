#!/bin/bash

# 激活虚拟环境
source bin/activate

# 检查参数数量
if [ $# -ne 1 ]; then
    echo "Usage: $0 <model_size>"
    echo "  model_size: 4b or 27b"
    exit 1
fi

MODEL_SIZE=$1

# 公共参数默认值（避免未定义）
MODEL_PATH=""
GPU_MEMORY_UTILIZATION=""
PORT=""
MAX_MODEL_LEN=""
MAX_SEQS_NUM=""

# 用于收集条件性参数的数组
EXTRA_ARGS=()

if [ "$MODEL_SIZE" = "4b" ]; then
    MODEL_PATH="/root/zhb/vllm/qwen3.5-4b"
    GPU_MEMORY_UTILIZATION=0.2
    PORT=8002
    MAX_MODEL_LEN=4096
    MAX_SEQS_NUM=16
    # 加载lora权重
    EXTRA_ARGS+=(--enable-lora)
    EXTRA_ARGS+=(--lora-modules chat_lora=/root/zhb/llamafactory/saves/Qwen3.5-4B-Base/lora/train_2026-05-22-09-14-35)
    EXTRA_ARGS+=(--max-lora-rank 32)
    # 仅 4b 模型有效的参数
    # 这组参数占用现存 8G
    # EXTRA_ARGS+=(--language-model-only)

elif [ "$MODEL_SIZE" = "9b" ]; then
    MODEL_PATH="/root/zhb/vllm/qwen3.5-9b"
    GPU_MEMORY_UTILIZATION=0.3
    PORT=8002
    MAX_MODEL_LEN=4096
    MAX_SEQS_NUM=16
    # 加载lora权重
    EXTRA_ARGS+=(--enable-lora)
    EXTRA_ARGS+=(--lora-modules chat_lora=/root/zhb/llamafactory/saves/Qwen3.5-9B-Base/lora/train_2026-05-22-11-12-26)
    EXTRA_ARGS+=(--max-lora-rank 32)

elif [ "$MODEL_SIZE" = "27b" ]; then
    MODEL_PATH="/root/zhb/vllm/qwen3.6-27b-fp8"
    GPU_MEMORY_UTILIZATION=0.9
    PORT=20265
    MAX_MODEL_LEN=131072
    MAX_SEQS_NUM=8
    # 仅 27b 模型有效的参数
    EXTRA_ARGS+=(--enable-chunked-prefill)
    EXTRA_ARGS+=(--enable-prefix-caching)
    EXTRA_ARGS+=(--max_num_batched_tokens 8192)
    EXTRA_ARGS+=(--reasoning-parser qwen3)
    EXTRA_ARGS+=(--enable-auto-tool-choice)
    EXTRA_ARGS+=(--tool-call-parser qwen3_coder)
    EXTRA_ARGS+=(--dtype bfloat16)
    EXTRA_ARGS+=(-O3)
    # 启动MTP
    # EXTRA_ARGS+=(--enforce-eager)
    # EXTRA_ARGS+=(--speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":1}')

elif [ "$MODEL_SIZE" = "27b-awq" ]; then
    MODEL_PATH="/root/zhb/vllm/qwen3.6-27b-awq-int4"
    GPU_MEMORY_UTILIZATION=0.9
    PORT=20265
    MAX_MODEL_LEN=131072
    MAX_SEQS_NUM=8
    # 仅 27b 模型有效的参数
    EXTRA_ARGS+=(--enable-chunked-prefill)
    EXTRA_ARGS+=(--enable-prefix-caching)
    EXTRA_ARGS+=(--quantization compressed-tensors)
    EXTRA_ARGS+=(--dtype float16)
    EXTRA_ARGS+=(--max_num_batched_tokens 8192)
    EXTRA_ARGS+=(--reasoning-parser qwen3)
    EXTRA_ARGS+=(--enable-auto-tool-choice)
    EXTRA_ARGS+=(--tool-call-parser qwen3_coder)
    EXTRA_ARGS+=(-O3)

else
    echo "Error: Invalid model size '$MODEL_SIZE'. Choose '4b' '9b' or '27b'."
    exit 1
fi

# 启动 vLLM 服务
vllm serve "$MODEL_PATH" \
    --served-model-name agent_llm \
    --port "$PORT" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max_num_seqs "$MAX_SEQS_NUM" \
    --allowed-local-media-path /root/zhb \
    "${EXTRA_ARGS[@]}"
