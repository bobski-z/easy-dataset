#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
modules包初始化文件

包说明：
    modules包是AI亲情陪护系统服务端的核心业务模块集合，包含四个主要
    功能模块：ASR（语音识别）、LLM（大语言模型）、TTS（文本转语音）
    和数字人视频生成。

模块说明：
    - asr: 语音识别模块，负责将用户语音转换为文本
    - llm: 大语言模型模块，负责生成AI对话回复
    - tts: 文本转语音模块，负责将文本转换为语音
    - digital_person: 数字人模块，负责生成数字人说话视频

使用示例：
    from server.modules.asr import recognize_speech
    from server.modules.llm import chat
    from server.modules.tts import text_to_speech
    from server.modules.digital_person import generate_streaming_video

版本信息：
    __version__: 包版本号，当前版本 1.0.0
    __author__: 开发者名称/团队名称

创建日期：2026-04-20
最后修改：2026-04-20
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

__version__ = __version__
__author__ = "AI亲情陪护系统"