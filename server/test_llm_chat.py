#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LLM对话测试程序

功能说明：
    直接调用llm模块的chat函数，与LLM进行多轮文本对话测试。

使用方法：
    在 server 目录下运行:
        python test_llm_chat.py

退出方式：
    输入 quit 或 exit 退出
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncio
from modules.llm import chat


async def main():
    username = input("请输入用户名 (直接回车跳过): ").strip() or ""
    print("=" * 50)
    print("LLM对话测试 - 输入 quit 退出")
    print("=" * 50)

    while True:
        user_text = input("\n你: ").strip()
        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            print("退出对话测试")
            break

        try:
            reply = await chat(user_text, username)
            print(f"\nAI: {reply}")
        except Exception as e:
            print(f"\n[错误] {e}")


if __name__ == "__main__":
    asyncio.run(main())
