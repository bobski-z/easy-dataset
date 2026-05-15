#!/bin/bash

# 激活虚拟环境
source bin/activate

# 部署模型
qwen-asr-serve  /root/zhb/vllm-qwen-asr/qwen3-asr-1.7b \
--gpu-memory-utilization 0.11 \
--max_model_len 1024 \
--host 0.0.0.0 \
--port 8001 \
--allowed-local-media-path /root/zhb

# 以上这组参数，占用现存 13G