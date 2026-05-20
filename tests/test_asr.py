#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ASR 测试模块

功能说明：
    本测试程序用于验证 ASR 语音识别功能的正确性，调用公网模型对本地语音文件进行识别。

主要功能：
    - 加载 config 配置文件中的 ASR 参数
    - 调用公网 siliconflow API 进行语音识别
    - 保存测试结果到指定目录

技术架构：
    - 使用 requests 库调用公网 ASR API
    - 支持 WAV/mp3 格式音频文件测试
    - 自动保存测试日志和结果

创建日期：2026-05-19
最后修改：2026-05-19
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

from config.config import (
    PUBLICASR_HOST, PUBLICASR_MODEL, PUBLICASR_KEY
)
from loguru import logger
import requests
import argparse


def recognize_speech(audio_path: str) -> str:
    """
    调用公网 ASR 服务（siliconflow）进行语音识别

    参数说明：
        audio_path (str): 音频文件路径

    返回：
        str: 识别后的文本内容

    异常：
        Exception: 当识别失败时抛出异常
    """
    url = PUBLICASR_HOST
    headers = {"Authorization": f"Bearer {PUBLICASR_KEY}"}

    try:
        # 读取音频文件
        with open(audio_path, 'rb') as f:
            audio_data = f.read()

        # 构建表单数据
        files = {
            'model': (None, PUBLICASR_MODEL),
            'file': (Path(audio_path).name, audio_data, 'audio/wav')
        }

        response = requests.post(url, headers=headers, files=files, timeout=300)
        response.raise_for_status()

        asr_result = response.json()
        logger.info(f"HTTP Status: {response.status_code}")

        # 解析返回的文本
        if 'text' in asr_result:
            result_content = asr_result['text']
        elif 'content' in asr_result:
            result_content = asr_result['content']
        elif 'choices' in asr_result and len(asr_result['choices']) > 0:
            result_content = asr_result['choices'][0]['message']['content']
            # 去掉前缀元数据（如 "language Chinese<asr_text>"）
            if ">" in result_content:
                result_content = result_content.split(">", 1)[1]
        else:
            raise Exception(f"返回结果格式未知：{asr_result}")

        logger.info(f"识别结果：{result_content}")
        return result_content

    except FileNotFoundError:
        raise Exception(f"音频文件不存在：{audio_path}")
    except requests.RequestException as e:
        raise Exception(f"ASR 服务调用失败：{str(e)}")
    except Exception as e:
        raise Exception(f"ASR 处理失败：{str(e)}")


def main():
    """主函数：执行 ASR 测试"""
    parser = argparse.ArgumentParser(description='ASR 语音识别测试程序')
    parser.add_argument('audio_file', help='要测试的音频文件路径')
    parser.add_argument('--output', '-o', default=None, help='输出结果文件路径（可选）')

    args = parser.parse_args()

    audio_file = Path(args.audio_file)
    if not audio_file.exists():
        logger.error(f"文件不存在：{audio_file}")
        return 1

    logger.info(f"开始识别：{audio_file.absolute()}")
    logger.info(f"使用模型：{PUBLICASR_MODEL}")
    logger.info(f"API 地址：{PUBLICASR_HOST}")

    try:
        result = recognize_speech(str(audio_file))

        logger.success(f"识别成功！结果：{result}")

        # 保存到输出文件
        output_path = args.output or Path(__file__).parent / "asr_result.txt"
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(result)
        logger.info(f"结果已保存到：{output_path}")

        return 0

    except Exception as e:
        logger.error(f"测试失败：{e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
