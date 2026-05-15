#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TTS API测试程序

功能说明：
    直接调用TTS模块的text_to_speech函数，测试文本转语音功能。
    只需传入文本，其他参数使用默认值。

使用方法：
    在 server 目录下运行:
        python test_tts_api.py

退出方式：
    输入 quit 或 exit 退出
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncio
from modules.tts import text_to_speech

# 默认语音参考样本路径
DEFAULT_AUDIO_SAMPLE = str(
    Path(__file__).resolve().parent.parent
    / "server" / "modules" / "nanovllm-voxcpm" / "deployment" / "prompt_audio.wav"
)


async def main():
    print("=" * 50)
    print("TTS API测试 - 输入 quit 退出")
    print(f"默认参考音频: {DEFAULT_AUDIO_SAMPLE}")
    print("=" * 50)

    while True:
        text = input("\n请输入要转换的文本: ").strip()
        if not text:
            continue
        if text.lower() in ("quit", "exit"):
            print("退出TTS测试")
            break

        try:
            audio_path = await text_to_speech(text, DEFAULT_AUDIO_SAMPLE)
            print(f"\n[成功] 音频已生成: {audio_path}")
        except Exception as e:
            print(f"\n[错误] {e}")


if __name__ == "__main__":
    asyncio.run(main())
