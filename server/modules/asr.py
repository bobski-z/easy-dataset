#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
语音识别（ASR）模块

功能说明：
    本模块提供语音识别功能，支持本地和公网两种 ASR 服务模式，将用户语音
    转换为文本。该模块是 AI 亲情陪护系统的核心组件之一，负责处理用户的语音输入。

主要功能：
    - recognize_speech: 将音频文件转换为文本
    - 支持本地 ASR 服务调用模式
    - 支持公网 siliconflow API 调用模式
    - 返回识别结果文本供后续 LLM 处理

技术架构：
    - 本地模式：调用本地 vLLM ASR 服务 (http://localhost:8001)
    - 公网模式：调用 siliconflow FunAudioLLM/SenseVoiceSmall 模型
    - 通过 config.config 中的 ASR_USE_LOCAL 变量切换模式

使用示例：
    from server.modules.asr import recognize_speech

    text = await recognize_speech(audio_path)

创建日期：2026-04-20
最后修改：2026-05-19
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

import requests
from loguru import logger
from config.config import (
    LOCALASR_HOST, LOCALASR_PORT,
    ASR_USE_LOCAL,
    PUBLICASR_HOST, PUBLICASR_MODEL, PUBLICASR_KEY
)


async def recognize_speech(audio_path: str) -> str:
    """
    识别语音文件并返回文本（调用本地或公网 ASR 服务）

    参数说明：
        audio_path (str): 音频文件路径，支持 WAV/mp3 格式（绝对路径）

    返回值：
        str: 识别后的文本内容

    异常：
        Exception: 当 ASR 服务调用失败或返回格式异常时抛出

    处理流程：
        1. 根据 ASR_USE_LOCAL 配置选择本地或公网模型
        2. 本地模式：发送 POST 请求到本地 LLM 服务的 chat completions 接口
        3. 公网模式：通过表单上传音频到 siliconflow API
        4. 解析返回的 JSON 响应，提取文本内容
        5. 返回识别文本
    """
    # 根据配置选择 ASR 服务模式
    if ASR_USE_LOCAL:
        return _recognize_speech_local(audio_path)
    else:
        return await _recognize_speech_public(audio_path)


def _recognize_speech_local(audio_path: str) -> str:
    """
    调用本地 ASR 服务进行语音识别

    参数说明：
        audio_path (str): 音频文件路径

    返回：
        str: 识别后的文本内容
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
        response = requests.post(url, headers=headers, json=data, timeout=300)
        response.raise_for_status()

        asr_result = response.json()
        logger.info(f"本地 ASR API Response Status: {response.status_code}")

        if 'choices' not in asr_result or len(asr_result['choices']) == 0:
            raise Exception("本地 ASR 服务失败：返回结果中不包含 choices 字段")

        content = asr_result['choices'][0]['message']['content']
        # 去掉 ASR 返回的前缀元数据（如 "language Chinese<asr_text>"）
        if ">" in content:
            content = content.split(">", 1)[1]
        logger.info(f"本地 ASR API Response Content: {content}")
        return content
    except requests.RequestException as e:
        raise Exception(f"本地 ASR 服务调用失败：{str(e)}")
    except Exception as e:
        raise Exception(f"本地 ASR 处理失败：{str(e)}")


async def _recognize_speech_public(audio_path: str) -> str:
    """
    调用公网 ASR 服务（siliconflow）进行语音识别

    参数说明：
        audio_path (str): 音频文件路径

    返回：
        str: 识别后的文本内容

    API 参考：
        curl --request POST \\
          --url https://api.siliconflow.cn/v1/audio/transcriptions \\
          -H "Authorization: Bearer <YOUR_API_KEY>" \\
          -F "file=@path/to/your/audio.mp3" \\
          -F "model=FunAudioLLM/SenseVoiceSmall"
    """
    import io

    url = PUBLICASR_HOST
    headers = {"Authorization": f"Bearer {PUBLICASR_KEY}"}

    try:
        # 读取音频文件
        with open(audio_path, 'rb') as f:
            audio_data = io.BytesIO(f.read())

        # 构建表单数据
        files = {
            'model': (None, PUBLICASR_MODEL),
            'file': ('audio.wav', audio_data, 'audio/wav')
        }

        response = requests.post(url, headers=headers, files=files, timeout=300)
        response.raise_for_status()

        asr_result = response.json()
        logger.info(f"公网 ASR API Response Status: {response.status_code}")

        # 解析 siliconflow 返回的文本
        if 'text' in asr_result:
            result_content = asr_result['text']
        elif 'content' in asr_result:
            result_content = asr_result['content']
        elif 'choices' in asr_result and len(asr_result['choices']) > 0:
            result_content = asr_result['choices'][0]['message']['content']
        else:
            raise Exception(f"公网 ASR 服务失败：返回结果格式未知，{asr_result}")

        logger.info(f"公网 ASR API Response Content: {result_content}")
        return result_content
    except FileNotFoundError:
        raise Exception(f"音频文件不存在：{audio_path}")
    except requests.RequestException as e:
        raise Exception(f"公网 ASR 服务调用失败：{str(e)}")
    except Exception as e:
        raise Exception(f"公网 ASR 处理失败：{str(e)}")
