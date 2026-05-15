#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
文本转语音（TTS）模块

功能说明：
    本模块提供文本转语音功能，通过调用TTS API服务实现。
    通过分析用户的语音参考样本，生成与参考音色一致的自然语音。
    该模块是AI亲情陪护系统的核心组件之一，负责将LLM生成的回复文本转换为语音输出。

主要功能：
    - text_to_speech: 将文本转换为语音（同步）
    - text_to_speech_streaming: 将文本转换为语音（异步）
    - 调用TTS API服务，不依赖本地模型
    - 支持语音参考来保持音色一致性
    - 支持流式生成

技术架构：
    - 核心服务: TTS API (基于VoxCPM2)
    - 推理模式: 远程API调用
    - 音频格式: WAV (48kHz采样率)
    - 支持RTF（实时因子）性能监控

依赖配置：
    - TTS_HOST: TTS服务主机地址
    - TTS_PORT: TTS服务端口
    - TTS_PREFIX: TTS接口前缀

性能指标：
    - RTF (Real-Time Factor): 合成耗时/音频时长
    - RTF < 1: 实时合成（理想状态）
    - RTF = 1: 刚好实时
    - RTF > 1: 非实时

使用示例：
    from server.modules.tts import text_to_speech, text_to_speech_streaming

    audio_path = await text_to_speech(reply_text, audio_sample_path, username)
    audio_data = await text_to_speech_streaming(reply_text, audio_sample_path, username)

创建日期：2026-04-20
最后修改：2026-04-28
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

import datetime
import json
import os
import aiohttp
from loguru import logger

# 导入配置
from config.config import TTS_HOST, TTS_PORT, TTS_PREFIX, DATA_TTS_DIR
from typing import AsyncIterator

# TTS API基础URL
TTS_API_BASE_URL = f"http://{TTS_HOST}:{TTS_PORT}"
TTS_API_URL = f"{TTS_API_BASE_URL}{TTS_PREFIX}"

# 目标采样率
TARGET_SR = 48000


async def check_tts_service():
    """
    检查TTS API服务是否可用

    返回值：
        bool: 服务是否可用
    """
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{TTS_API_BASE_URL}/health", timeout=5) as response:
                return response.status == 200
    except Exception as e:
        logger.warning(f"TTS服务健康检查失败: {e}")
        return False


async def text_to_speech(text: str, audio_sample_path: str, username: str = "default",
                        cfg_value: float = 2.0, inference_timesteps: int = 10,
                        instruction: str = None, prompt_text_content: str = None) -> str:
    """
    将文本转换为语音

    参数说明：
        text (str): 要转换的文本内容，通常来自LLM的回复
        audio_sample_path (str): 语音参考样本路径，用于保持音色一致性
        username (str): 用户名，用于生成唯一的输出文件名
        cfg_value (float): 配置值，范围0.0-5.0
        inference_timesteps (int): 推理步数，范围1-50
        instruction (str): 可选的控制指令，例如 "(faster, cheerful)"
        prompt_text_content (str): 提示文本，传入后将启用提示文本控制模式

    返回值：
        str: 生成的语音文件路径（WAV格式）

    异常：
        FileNotFoundError: 当音频样本文件不存在时抛出
        Exception: 当API调用失败时抛出

    处理流程：
        1. 验证音频样本文件存在
        2. 调用TTS API服务生成语音
        3. 将生成的音频保存到指定目录
        4. 返回生成的语音文件路径
    """
    # 验证音频样本文件存在
    if not os.path.exists(audio_sample_path):
        raise FileNotFoundError(f"音频样本文件不存在: {audio_sample_path}")

    # 构建请求数据
    request_data = {
        "text": text,
        "reference_audio_path": audio_sample_path,
        "username": username,
        "cfg_value": cfg_value,
        "inference_timesteps": inference_timesteps,
    }

    # 添加可选参数
    if instruction:
        request_data["instruction"] = instruction
    if prompt_text_content:
        request_data["prompt_text_content"] = prompt_text_content

    logger.info(f"调用TTS API生成语音: {text[:50]}...")

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(TTS_API_URL, json=request_data, timeout=300) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"TTS API调用失败: HTTP {response.status}, {error_text}")

                result = await response.json()
                output_path = result.get("file_path")

                if not output_path:
                    raise Exception("TTS API返回结果中缺少output_path")

                logger.info(f"TTS API调用成功，音频文件路径: {output_path}")
                return output_path

    except aiohttp.ClientError as e:
        logger.error(f"TTS API连接失败: {e}")
        raise Exception(f"TTS服务连接失败，请检查服务是否启动: {e}")
    except Exception as e:
        logger.error(f"TTS生成失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise


async def text_to_speech_streaming(text: str, audio_sample_path: str, username: str = "default",
                        cfg_value: float = 2.0, inference_timesteps: int = 10,
                        instruction: str = None, prompt_text_content: str = None) -> bytes:
    """
    流式文本转语音（逐句合成）

    参数说明：
        text (str): 要转换的文本内容（单句）
        audio_sample_path (str): 语音参考样本路径
        username (str): 用户名

    返回值：
        bytes: 合成的音频数据（WAV格式）

    异常：
        Exception: 当API调用失败时抛出
    """
    # 验证音频样本文件存在
    if not os.path.exists(audio_sample_path):
        raise FileNotFoundError(f"音频样本文件不存在: {audio_sample_path}")

    # 构建请求数据
    request_data = {
        "text": text,
        "reference_audio_path": audio_sample_path,
        "prompt_text_content": prompt_text_content,
        "username": username,
        "cfg_value": cfg_value,
        "inference_timesteps": inference_timesteps,
        "instruction": instruction,
    }

    logger.info(f"调用TTS API流式合成语音: {text[:50]}...")

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(TTS_API_URL, json=request_data, timeout=300) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise Exception(f"TTS API调用失败: HTTP {response.status}, {error_text}")

                result = await response.json()
                output_path = result.get("output_path")

                if not output_path:
                    raise Exception("TTS API返回结果中缺少output_path")

                # # 读取生成的音频文件
                # with open(output_path, 'rb') as f:
                #     audio_data = f.read()

                logger.info(f"流式TTS API调用成功，音频文件: {output_path}")
                return output_path

    except aiohttp.ClientError as e:
        logger.error(f"TTS API连接失败: {e}")
        raise Exception(f"TTS服务连接失败，请检查服务是否启动: {e}")
    except Exception as e:
        logger.error(f"流式TTS合成失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise

async def text_to_speech_streaming_sentences(
    text: str,
    audio_sample_path: str,
    username: str = "default",
    cfg_value: float = 2.0,
    inference_timesteps: int = 10,
    instruction: str = None,
    prompt_text_content: str = None,
) -> AsyncIterator[dict]:
    """
    逐句 TTS 流式生成器
    调用 /tts 端点，返回每句的音频文件路径（NDJSON）
    yield: {"sentence_index": int, "file_path": str, "rtf": float}
    """
    if not os.path.exists(audio_sample_path):
        raise FileNotFoundError(f"音频样本文件不存在: {audio_sample_path}")

    request_data = {
        "text": text,
        "reference_audio_path": audio_sample_path,
        "username": username,
        "cfg_value": cfg_value,
        "inference_timesteps": inference_timesteps,
    }
    if instruction:
        request_data["instruction"] = instruction
    if prompt_text_content:
        request_data["prompt_text_content"] = prompt_text_content

    tts_streaming_url = f"{TTS_API_BASE_URL}/tts"
    logger.info(f"调用流式 TTS API: {text[:50]}...")

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(tts_streaming_url, json=request_data, timeout=300) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    raise Exception(f"TTS 流式 API 调用失败: HTTP {resp.status}, {error_text}")

                # 逐行解析 NDJSON
                async for line in resp.content:
                    line = line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        yield data
                    except json.JSONDecodeError:
                        logger.error(f"解析 TTS 流数据失败: {line}")
                        continue
    except aiohttp.ClientError as e:
        logger.error(f"TTS API 连接失败: {e}")
        raise Exception(f"TTS 服务连接失败: {e}")