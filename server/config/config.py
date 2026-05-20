#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
API接口配置文件

功能说明：
    本配置文件定义了AI亲情陪护系统服务端的所有配置参数，包括：
    - API服务主机地址和端口配置
    - 语音识别(ASR)服务配置
    - 大语言模型(LLM)服务配置（支持本地和公网两种模式）
    - 文本转语音(TTS)服务配置
    - 数字人生成服务配置
    - 数据存储目录配置（相对路径，以server目录为根）

配置项说明：
    API_HOST/PORT/PREFIX: FastAPI服务的基本配置
    LOCALASR_HOST/PORT: 语音识别服务配置
    LOCAL_LLM_MODEL/URL/KEY: 大语言模型配置，支持本地vLLM模式
    TTS_HOST/PORT/PREFIX: 文本转语音服务配置
    SOULX_ROOT/CKPT_DIR/WAV2VEC_DIR/MODEL_TYPE等: 数字人SoulX模型配置
    DATA_*_DIR: 数据存储目录配置（相对路径）
    MAX_SENTENCE_LENGTH: 分句最大长度

使用方式：
    from server.config.config import (
        API_HOST, API_PORT, API_PREFIX,
        LOCALASR_HOST, LOCALASR_PORT,
        LOCAL_LLM_MODEL, LOCAL_LLM_URL, LOCAL_LLM_KEY,
        TTS_HOST, TTS_PORT, TTS_PREFIX,
        DATA_UPLOAD_DIR, DATA_VIDEO_DIR, DATA_TTS_DIR,
        MAX_SENTENCE_LENGTH,
    )

创建日期：2026-04-20
最后修改：2026-04-29
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

import os

# 获取当前配置文件所在目录，即 server/config/
CONFIG_DIR = Path(__file__).resolve().parent
# 服务端根目录，即 server/
SERVER_DIR = CONFIG_DIR.parent

# ==================== API服务配置 ====================
API_HOST = "0.0.0.0"  # API服务主机地址
API_PORT = 20261  # API服务端口
API_PREFIX = "/chat"  # API接口前缀

# ==================== 语音识别（ASR）配置 ====================
LOCALASR_HOST = "localhost"  # 本地ASR API服务地址
LOCALASR_PORT = 8001  # 本地ASR API服务端口

# ASR 模型选择开关：True 使用本地模型，False 使用公网模型
ASR_USE_LOCAL = True

PUBLICASR_HOST = "https://api.siliconflow.cn/v1/audio/transcriptions"
PUBLICASR_MODEL = "FunAudioLLM/SenseVoiceSmall"  # 公网ASR API服务模型
PUBLICASR_KEY = "sk-cioljyeithbjrjdhxlodasrlwpbfemaujpieyhubqgefbfwc"  # 公网ASR API服务密钥


# ==================== 大语言模型（LLM）配置 ====================
LOCAL_LLM_MODEL = "agent_llm"  # 大语言模型
LOCAL_LLM_URL = "http://localhost:8002/v1"  # LLM API地址
LOCAL_LLM_KEY = "EMPTY"  # LLM API密钥
# LOCAL_LLM_MODEL = "agent_llm"  # 大语言模型
# LOCAL_LLM_URL = "http://localhost:8002/v1"  # LLM API地址
# LOCAL_LLM_KEY = "EMPTY"  # LLM API密钥

# LOCAL_LLM_MODEL = "qwen3.5-flash-2026-02-23"  # 大语言模型
# LOCAL_LLM_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# LOCAL_LLM_KEY = "sk-2c23e3b6a0ee4f3ebf8c5c2a3f62fcb6"


# ==================== TTS（文本转语音）服务配置 ====================
TTS_HOST = "localhost"  # TTS服务主机地址
TTS_PORT = 8003  # TTS服务端口
TTS_PREFIX = "/tts"  # TTS接口前缀

# ==================== 数字人生成服务配置 ====================

# SoulX-FlashHead 项目根目录（相对路径）
SOULX_ROOT = SERVER_DIR / "modules" / "SoulX-FlashHead"

# ==================== 模型与生成参数 ====================
CHUNKS_PER_SEGMENT = 1
CKPT_DIR = SOULX_ROOT / "models" / "SoulX-FlashHead-1_3B"   # 模型权重目录
WAV2VEC_DIR = SOULX_ROOT / "models" / "wav2vec2-base-960h" # 音频特征模型目录
MODEL_TYPE = "lite"                # 可选 "lite" 或 "pro"
USE_FACE_CROP = True
RANDOM_SEED = 2026

# ==================== 数据存储目录配置（相对路径） ====================
DATA_DIR = SERVER_DIR / "data"  # 数据根目录

DATA_UPLOAD_DIR = DATA_DIR / "upload"  # 用户上传文件目录
os.makedirs(DATA_UPLOAD_DIR, exist_ok=True)

DATA_TTS_DIR = DATA_DIR / "tts"  # TTS生成音频文件目录
os.makedirs(DATA_TTS_DIR, exist_ok=True)

DATA_VIDEO_DIR = DATA_DIR / "video"  # 数字人生成视频文件目录
os.makedirs(DATA_VIDEO_DIR, exist_ok=True)

# ==================== 业务常量配置 ====================
MAX_SENTENCE_LENGTH = 30  # 分句最大长度（字符数）

