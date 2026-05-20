#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LLM对话测试程序

功能说明：
    加载config配置参数，直接调用llm模块的chat函数，
    与LLM进行多轮文本对话测试，验证对话功能及输出格式解析。

主要功能：
    - 加载并显示LLM配置参数（模型、URL、是否使用本地模型）
    - 多轮交互式对话测试
    - 解析并展示chat返回的instruct/content结构

技术架构：
    - 核心服务: 本地vLLM / 公网LLM（由LLM_USE_LOCAL控制）
    - 推理模式: 同步调用

使用方法：
    在项目根目录下运行:
        python tests/test_llm_chat.py

退出方式：
    输入 quit 或 exit 退出

创建日期：2026-05-19
最后修改：2026-05-19
"""

import sys
from pathlib import Path

# 项目根目录（供 _version 模块使用）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# server 目录（供 config / modules 相对导入使用）
SERVER_DIR = PROJECT_ROOT / "server"
sys.path.insert(0, str(SERVER_DIR))

import asyncio
from loguru import logger

from config.config import (
    LOCAL_LLM_MODEL, LOCAL_LLM_URL, LOCAL_LLM_KEY,
    PUBLIC_LLM_MODEL, PUBLIC_LLM_URL, PUBLIC_LLM_KEY,
    LLM_USE_LOCAL,
)
from modules.llm import chat


def print_config():
    """打印当前LLM配置参数"""
    mode = "本地模型" if LLM_USE_LOCAL else "公网模型"
    print("=" * 50)
    print(f"LLM模式: {mode} (LLM_USE_LOCAL={LLM_USE_LOCAL})")
    if LLM_USE_LOCAL:
        print(f"模型名称: {LOCAL_LLM_MODEL}")
        print(f"API地址:  {LOCAL_LLM_URL}")
        print(f"API密钥:  {LOCAL_LLM_KEY}")
    else:
        print(f"模型名称: {PUBLIC_LLM_MODEL}")
        print(f"API地址:  {PUBLIC_LLM_URL}")
        print(f"API密钥:  {PUBLIC_LLM_KEY}")
    print("=" * 50)


async def main():
    print_config()

    username = input("请输入用户名 (直接回车跳过): ").strip() or ""
    print("LLM对话测试 - 输入 quit 退出")
    print("-" * 50)

    while True:
        user_text = input("\n你: ").strip()
        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            print("退出对话测试")
            break

        try:
            result = await chat(user_text, username)
            instruct = result.get("instruct", "")
            content = result.get("content", "")
            if instruct:
                print(f"\n  [语气] {instruct}")
            print(f"\nAI: {content}")
        except Exception as e:
            logger.error(f"对话失败: {e}")
            print(f"\n[错误] {e}")


if __name__ == "__main__":
    asyncio.run(main())