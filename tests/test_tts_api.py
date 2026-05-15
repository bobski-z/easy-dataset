#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NanoLLM-VoxCPM TTS API 客户端测试脚本

测试前确保:
  1. TTS服务已启动 (默认 localhost:8003)
  2. 存在可用的参考音频文件 (WAV格式)

用法:
    # 使用默认配置
    python tests/test_tts_api.py

    # 指定服务和音频路径
    python tests/test_tts_api.py --host 127.0.0.1 --port 8003 --audio /path/to/reference.wav

    # 仅测试健康检查
    python tests/test_tts_api.py --test health

    # 运行所有测试
    python tests/test_tts_api.py --test all
"""

import argparse
import json
import os
import sys
import time
import asyncio
from pathlib import Path
from typing import Optional

try:
    import aiohttp
    import requests
except ImportError:
    print("请先安装依赖: pip install aiohttp requests")
    sys.exit(1)


DEFAULT_HOST = "localhost"
DEFAULT_PORT = 8003
TTS_PREFIX = "/tts"
HEALTH_PREFIX = "/health"
DEFAULT_AUDIO_PATH = "/root/zhb/ai-companion-uat/server_v1/data/upload/user001/user001_audio.wav"


def build_url(host: str, port: int, prefix: str) -> str:
    return f"http://{host}:{port}{prefix}"


# ---------------------------------------------------------------------------
# 同步测试 (requests)
# ---------------------------------------------------------------------------
def test_health_sync(host: str, port: int) -> bool:
    """健康检查接口测试"""
    url = build_url(host, port, HEALTH_PREFIX)
    print(f"[同步] GET {url}")
    try:
        resp = requests.get(url, timeout=10)
        print(f"  状态码: {resp.status_code}")
        print(f"  响应: {resp.text}")
        return resp.status_code == 200
    except requests.RequestException as e:
        print(f"  失败: {e}")
        return False


def test_tts_basic(host: str, port: int, audio_path: str) -> bool:
    """基础TTS测试 - 只传必填参数"""
    url = build_url(host, port, TTS_PREFIX)
    payload = {
        "text": "哎哟，打工人不容易啊。我这老骨头遛个弯都喘，您比我可强多了嘛[laughing]。",
        "reference_audio_path": audio_path,
        "username": "test_basic",
    }
    print(f"[同步] POST {url}")
    print(f"  请求: {json.dumps(payload, ensure_ascii=False)}")
    return _run_tts_request(url, payload)


def test_tts_full_params(host: str, port: int, audio_path: str) -> bool:
    """完整参数测试 - 包含所有可选参数"""
    url = build_url(host, port, TTS_PREFIX)
    payload = {
        "text": "今天天气真好，适合出去散步。",
        "reference_audio_path": audio_path,
        "username": "test_full",
        "cfg_value": 3.0,
        "inference_timesteps": 10,
        "instruction": "(faster, cheerful)",
        "prompt_text_content": "请用欢快的语气朗读",
    }
    print(f"[同步] POST {url}")
    print(f"  请求: {json.dumps(payload, ensure_ascii=False)}")
    return _run_tts_request(url, payload)


def test_tts_instruction_only(host: str, port: int, audio_path: str) -> bool:
    """仅带控制指令测试"""
    url = build_url(host, port, TTS_PREFIX)
    payload = {
        "text": "慢慢说，注意每个字都清晰。",
        "reference_audio_path": audio_path,
        "username": "test_instruction",
        "instruction": "(slower, serious)",
    }
    print(f"[同步] POST {url}")
    print(f"  请求: {json.dumps(payload, ensure_ascii=False)}")
    return _run_tts_request(url, payload)


def test_tts_prompt_text(host: str, port: int, audio_path: str) -> bool:
    """提示文本控制测试"""
    url = build_url(host, port, TTS_PREFIX)
    payload = {
        "text": "Welcome to the test.",
        "reference_audio_path": audio_path,
        "username": "test_prompt",
        "prompt_text_content": "Welcome to the test.",
    }
    print(f"[同步] POST {url}")
    print(f"  请求: {json.dumps(payload, ensure_ascii=False)}")
    return _run_tts_request(url, payload)


def test_tts_long_text(host: str, port: int, audio_path: str) -> bool:
    """长文本测试"""
    url = build_url(host, port, TTS_PREFIX)
    long_text = (
        "人工智能是计算机科学的一个分支，它试图了解智能的本质，并生产出一种新的能以人类智能相似的方式"
        "做出反应的智能机器。该领域的研究包括机器人、语言识别、图像识别、自然语言处理和专家系统等。"
        "人工智能从诞生以来，理论和技术日益成熟，应用领域也不断扩大，可以设想未来人工智能带来的科技"
        "改进，将在人类智能的基础上，再加上机器智能。"
    )
    payload = {
        "text": long_text,
        "reference_audio_path": audio_path,
        "username": "test_long",
    }
    print(f"[同步] POST {url}")
    print(f"  请求文本长度: {len(long_text)} 字符")
    return _run_tts_request(url, payload)


def test_tts_error_empty_text(host: str, port: int, audio_path: str) -> bool:
    """错误处理测试 - 空文本"""
    url = build_url(host, port, TTS_PREFIX)
    payload = {
        "text": "",
        "reference_audio_path": audio_path,
        "username": "test_error",
    }
    print(f"[同步] POST {url} (空文本，预期失败)")
    try:
        resp = requests.post(url, json=payload, timeout=300)
        if resp.status_code != 200:
            print(f"  预期失败 - 状态码: {resp.status_code}")
            print(f"  响应: {resp.text[:200]}")
            return True
        print(f"  警告: 空文本请求未报错，返回 {resp.text[:200]}")
        return False
    except requests.RequestException as e:
        print(f"  预期失败 - 异常: {e}")
        return True


def _run_tts_request(url: str, payload: dict) -> bool:
    """执行TTS请求并输出结果"""
    try:
        start = time.time()
        resp = requests.post(url, json=payload, timeout=300)
        elapsed = time.time() - start
        print(f"  状态码: {resp.status_code}")
        print(f"  耗时: {elapsed:.2f}s")

        if resp.status_code == 200:
            data = resp.json()
            file_path = data.get("file_path", "")
            print(f"  输出文件: {file_path}")
            if file_path and os.path.exists(file_path):
                size = os.path.getsize(file_path)
                print(f"  文件大小: {size / 1024:.1f} KB")
                return True
            print("  警告: 返回的文件路径不存在")
            return False
        else:
            print(f"  失败: {resp.text[:300]}")
            return False
    except requests.RequestException as e:
        print(f"  连接失败: {e}")
        return False


# ---------------------------------------------------------------------------
# 异步测试 (aiohttp)
# ---------------------------------------------------------------------------
async def test_tts_async(host: str, port: int, audio_path: str) -> bool:
    """异步TTS测试"""
    url = build_url(host, port, TTS_PREFIX)
    payload = {
        "text": "这是异步模式的测试。",
        "reference_audio_path": audio_path,
        "username": "test_async",
        "cfg_value": 2.0,
        "inference_timesteps": 5,
    }
    print(f"[异步] POST {url}")
    print(f"  请求: {json.dumps(payload, ensure_ascii=False)}")

    try:
        start = time.time()
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
                elapsed = time.time() - start
                print(f"  状态码: {resp.status}")
                print(f"  耗时: {elapsed:.2f}s")
                if resp.status == 200:
                    data = await resp.json()
                    file_path = data.get("file_path", "")
                    print(f"  输出文件: {file_path}")
                    return True
                else:
                    error_text = await resp.text()
                    print(f"  失败: {error_text[:300]}")
                    return False
    except Exception as e:
        print(f"  异常: {e}")
        return False


async def test_tts_concurrent(host: str, port: int, audio_path: str, count: int = 3) -> list:
    """并发TTS测试"""
    url = build_url(host, port, TTS_PREFIX)
    print(f"[异步] 并发测试 - 同时发送 {count} 个请求")

    texts = [
        "第一条并发请求测试。",
        "第二条并发请求测试。",
        "第三条并发请求测试。",
    ]

    async def single_request(index: int, text: str) -> bool:
        payload = {
            "text": text,
            "reference_audio_path": audio_path,
            "username": f"test_concurrent_{index}",
        }
        try:
            start = time.time()
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
                    elapsed = time.time() - start
                    if resp.status == 200:
                        data = await resp.json()
                        print(f"  请求#{index} 成功 - 耗时 {elapsed:.2f}s - {data.get('file_path', '')}")
                        return True
                    else:
                        print(f"  请求#{index} 失败 - HTTP {resp.status}")
                        return False
        except Exception as e:
            print(f"  请求#{index} 异常: {e}")
            return False

    tasks = [single_request(i, texts[i]) for i in range(min(count, len(texts)))]
    results = await asyncio.gather(*tasks)
    success = sum(1 for r in results if r)
    print(f"  并发结果: {success}/{len(results)} 成功")
    return results


# ---------------------------------------------------------------------------
# 性能基准测试
# ---------------------------------------------------------------------------
async def test_tts_benchmark(host: str, port: int, audio_path: str, rounds: int = 5) -> bool:
    """性能基准 - 测量RTF"""
    url = build_url(host, port, TTS_PREFIX)
    text = "人工智能正在改变我们的生活方式。"
    print(f"[基准] 运行 {rounds} 轮性能测试，文本: '{text}'")

    latencies = []
    for i in range(rounds):
        payload = {
            "text": text,
            "reference_audio_path": audio_path,
            "username": f"test_bench_{i}",
        }
        try:
            start = time.time()
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as resp:
                    elapsed = time.time() - start
                    if resp.status == 200:
                        data = await resp.json()
                        file_path = data.get("file_path", "")
                        # 估算音频时长 (粗略: 中文约4字/秒)
                        est_audio_dur = len(text) / 4.0
                        rtf = elapsed / est_audio_dur if est_audio_dur > 0 else 0
                        latencies.append((elapsed, rtf))
                        print(f"  轮次#{i + 1}: {elapsed:.2f}s (RTF={rtf:.3f})")
                    else:
                        print(f"  轮次#{i + 1}: HTTP {resp.status}")
        except Exception as e:
            print(f"  轮次#{i + 1}: 异常 {e}")

    if latencies:
        avg_lat = sum(l for l, _ in latencies) / len(latencies)
        avg_rtf = sum(r for _, r in latencies) / len(latencies)
        print(f"  平均延迟: {avg_lat:.2f}s, 平均RTF: {avg_rtf:.3f}")
        return True
    return False


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def find_sample_audio() -> Optional[str]:
    """尝试找到项目中的参考音频文件"""
    candidates = [
        # 用户可自定义的路径提示
    ]
    # 搜索项目中的 wav 文件
    project_root = Path(__file__).resolve().parent.parent
    wav_files = list(project_root.glob("**/*.wav"))
    wav_files = [f for f in wav_files if "output" not in str(f) and "tts_output" not in str(f)]
    if wav_files:
        return str(wav_files[0])
    return None


def main():
    parser = argparse.ArgumentParser(description="NanoLLM-VoxCPM TTS API 客户端测试")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"TTS服务地址 (默认: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"TTS服务端口 (默认: {DEFAULT_PORT})")
    parser.add_argument("--audio", default=DEFAULT_AUDIO_PATH, help=f"参考音频文件路径 (默认：{DEFAULT_AUDIO_PATH})")
    parser.add_argument(
        "--test",
        default="all",
        choices=["health", "basic", "full", "instruction", "prompt", "long", "error", "async", "concurrent", "benchmark", "all"],
        help="要运行的测试项 (默认: all)",
    )
    args = parser.parse_args()

    # 确定参考音频路径
    audio_path = args.audio or find_sample_audio()
    if not audio_path:
        print("未找到参考音频文件，请通过 --audio 指定路径")
        print("Usage: python tests/test_tts_api.py --audio /path/to/reference.wav")
        # 仅健康检查不需要音频
        if args.test in ("health",):
            pass
        else:
            sys.exit(1)

    host = args.host
    port = args.port
    test = args.test

    print(f"=" * 60)
    print(f"NanoLLM-VoxCPM TTS API 测试")
    print(f"目标服务: {build_url(host, port, '')}")
    print(f"参考音频: {audio_path}")
    print(f"=" * 60)

    results = {}

    # 健康检查
    if test in ("health", "all"):
        print("\n--- 健康检查 ---")
        results["health"] = test_health_sync(host, port)
        if not results["health"]:
            print("\n服务不可用，请确认TTS服务已启动")
            sys.exit(1)

    if audio_path is None:
        print("\n没有参考音频，无法继续TTS测试")
        sys.exit(1)

    # 验证音频文件
    if not os.path.exists(audio_path):
        print(f"参考音频文件不存在: {audio_path}")
        sys.exit(1)

    # 同步TTS测试
    if test in ("basic", "all"):
        print("\n--- 基础TTS测试 ---")
        results["basic"] = test_tts_basic(host, port, audio_path)

    if test in ("full", "all"):
        print("\n--- 完整参数TTS测试 ---")
        results["full_params"] = test_tts_full_params(host, port, audio_path)

    if test in ("instruction", "all"):
        print("\n--- 控制指令TTS测试 ---")
        results["instruction"] = test_tts_instruction_only(host, port, audio_path)

    if test in ("prompt", "all"):
        print("\n--- 提示文本TTS测试 ---")
        results["prompt_text"] = test_tts_prompt_text(host, port, audio_path)

    if test in ("long", "all"):
        print("\n--- 长文本TTS测试 ---")
        results["long_text"] = test_tts_long_text(host, port, audio_path)

    if test in ("error", "all"):
        print("\n--- 错误处理测试 ---")
        results["error_handling"] = test_tts_error_empty_text(host, port, audio_path)

    # 异步测试
    async def run_async_tests():
        if test in ("async", "all"):
            print("\n--- 异步TTS测试 ---")
            return {"async": await test_tts_async(host, port, audio_path)}
        return {}

    async def run_concurrent_tests():
        if test in ("concurrent", "all"):
            print("\n--- 并发TTS测试 ---")
            res = await test_tts_concurrent(host, port, audio_path, count=3)
            return {"concurrent": all(res)}
        return {}

    async def run_benchmark():
        if test in ("benchmark", "all"):
            print("\n--- 性能基准测试 ---")
            return {"benchmark": await test_tts_benchmark(host, port, audio_path)}
        return {}

    async def run_all_async():
        r1 = await run_async_tests()
        r2 = await run_concurrent_tests()
        r3 = await run_benchmark()
        return {**r1, **r2, **r3}

    results.update(asyncio.run(run_all_async()))

    # 汇总
    print(f"\n{'=' * 60}")
    print("测试结果汇总:")
    passed = 0
    failed = 0
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"  [{status}] {name}")
    print(f"\n总计: {passed} 通过, {failed} 失败, {len(results)} 项测试")
    print(f"{'=' * 60}")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
