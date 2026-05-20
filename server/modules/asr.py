#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
语音识别（ASR）模块

功能说明：
    本模块提供语音识别功能，通过调用本地ASR服务将用户语音
    转换为文本。该模块是AI亲情陪护系统的核心组件之一，负责处理用户的语音输入。

主要功能：
    - recognize_speech: 将音频文件转换为文本
    - 调用本地ASR服务进行语音识别
    - 返回识别结果文本供后续LLM处理

依赖服务：
    - 本地ASR API服务 (http://localhost:8001)
    - 使用Qwen3-ASR模型

使用示例：
    from server.modules.asr import recognize_speech

    text = await recognize_speech(audio_path)

创建日期：2026-04-20
最后修改：2026-04-28
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

import httpx
from loguru import logger
from config.config import LOCALASR_HOST, LOCALASR_PORT


# ASR服务端点
async def recognize_speech(audio_path: str) -> str:
    """
    识别语音文件并返回文本（调用本地LLM服务）

    参数说明：
        audio_path (str): 音频文件路径，支持WAV格式（绝对路径）

    返回值：
        str: 识别后的文本内容

    异常：
        Exception: 当ASR服务调用失败或返回格式异常时抛出

    处理流程：
        1. 构建请求体，包含音频文件URL
        2. 发送POST请求到本地LLM服务的chat completions接口
        3. 解析返回的JSON响应，提取content字段
        4. 返回识别文本
    """
    url = f"http://{LOCALASR_HOST}:{LOCALASR_PORT}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    
    data = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio_url",
                        "audio_url": {
                            "url": f"file://{audio_path}"
                        },
                    }
                ],
            }
        ]
    }
    
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url, headers=headers, json=data, timeout=300
            )
            response.raise_for_status()

            asr_result = response.json()
            logger.info(f"ASR API Response Status: {response.status_code}")

            if "choices" not in asr_result or len(asr_result["choices"]) == 0:
                raise Exception("ASR服务失败: 返回结果中不包含choices字段")

            content = asr_result["choices"][0]["message"]["content"]
            # 去掉 ASR 返回的前缀元数据（如 "language Chinese<asr_text>"）
            if ">" in content:
                content = content.split(">", 1)[1]
            logger.info(f"ASR API Response Content: {content}")
            return content
    except httpx.HTTPError as e:
        raise Exception(f"ASR服务调用失败: {str(e)}")
    except Exception as e:
        raise Exception(f"ASR处理失败: {str(e)}")