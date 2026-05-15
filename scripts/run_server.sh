#!/bin/bash

# 在 server dependency 上级目录下运行此脚本，启动服务器
# 默认版本目录
VERSION="v1.0.20260507"

# 解析命令行参数
while getopts "v:" opt; do
  case $opt in
    v)
      VERSION="$OPTARG"
      ;;
    \?)
      echo "Invalid option: -$OPTARG" >&2
      exit 1
      ;;
  esac
done

# 激活虚拟环境
source bin/activate

# 切换到指定版本目录
cd "$VERSION"/server || { echo "Directory $VERSION not found"; exit 1; }

# 启动服务器
python run_server.py