#!/bin/bash

# 在 server dependency 同级目录下运行此脚本，启动 TTS 服务
# 激活虚拟环境
source ../bin/activate

# 切换到指定版本目录
cd ./dependency/nanovllm-voxcpm || { echo "Directory ./dependency/nanovllm-voxcpm not found"; exit 1; }

# 启动服务器
python api-nanovllm-voxcpm.py
