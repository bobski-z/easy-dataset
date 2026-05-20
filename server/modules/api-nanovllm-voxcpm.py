#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基于 Nano-vLLM + VoxCPM2 的高性能 TTS 服务

功能说明：
    本模块提供基于 VoxCPM2 模型的高性能文本转语音服务，通过 Nano-vLLM 实现
    高效的批量推理和流式输出。支持逐句合成并发处理，合并后返回完整音频。

主要功能：
    - 文本转语音合成（支持流式输出）
    - 参考音频音色迁移
    - 逐句并发合成，提高合成效率
    - 音频缓存机制，减少重复计算
    - 支持 prompt 延续模式

技术架构：
    - 核心模型: VoxCPM2
    - 推理引擎: Nano-vLLM
    - 服务框架: FastAPI
    - 音频格式: WAV (48kHz采样率)

依赖配置：
    - MODEL_PATH: VoxCPM模型检查点路径
    - OUTPUT_BASE_DIR: 音频输出目录（可通过环境变量 DATA_TTS_DIR 覆盖）
    - TARGET_SAMPLE_RATE: 最终输出采样率（48000Hz）

API接口：
    POST /tts: 文本转语音合成接口
    POST /tts/streaming: 流式文本转语音接口

创建日期：2026-04-20
最后修改：2026-04-30
"""

import sys
from pathlib import Path
ai_companion_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ai_companion_root))
# 添加 nanovllm-voxcpm 包路径到 sys.path，以便导入 nanovllm_voxcpm 模块
nanovllm_voxcpm_path = Path(__file__).resolve().parent / "nanovllm-voxcpm"
sys.path.insert(0, str(nanovllm_voxcpm_path))
from _version import __version__, __author__

import asyncio
import io
import os
import re
import time
import uvicorn
from contextlib import asynccontextmanager
from typing import Dict, Optional, List

from server.config.config import DATA_TTS_DIR

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from scipy.signal import resample
from loguru import logger


# ---------- 配置 ----------
# 模型路径：相对于当前脚本所在目录的 nanovllm-voxcpm/checkpoints
MODEL_PATH = nanovllm_voxcpm_path / "checkpoints"
# 音频输出目录，从 config.py 统一获取
OUTPUT_BASE_DIR = str(DATA_TTS_DIR)
TARGET_SAMPLE_RATE = 48000          # 最终输出采样率


# ---------- 请求模型 ----------
class TTSRequest(BaseModel):
    text: str = Field(..., description="要合成的文本")
    reference_audio_path: str = Field(..., description="参考音频本地路径 (16kHz mono WAV)")
    username: str = Field(..., description="用户名，用于缓存及存储目录")
    cfg_value: float = Field(default=2.0, ge=0.0, le=5.0, description="classifier-free guidance 强度")
    inference_timesteps: int = Field(default=10, ge=1, le=50, description="去噪步数")
    instruction: Optional[str] = Field(default=None, description="可选控制指令，如 '(faster, cheerful)'")
    prompt_text_content: Optional[str] = Field(
        default=None,
        description="若提供，则启用 prompt 延续模式，参考音频同时作为 prompt 音频"
    )

PRIMARY_PUNCT = re.compile(r'([。！？；.!?;]+)')
SECONDARY_PUNCT = re.compile(r'([，,、]+)')
MAX_SENTENCE_LENGTH = 20   # 超过此长度才在逗号处做二级拆分
MIN_SENTENCE_LENGTH = 10   # 合并后每句的最小字符数

def split_text(text: str) -> List[str]:
    """两级分句：先按句号拆分，长句再在逗号处拆分，最后合并过短片段"""
    text = text.strip()
    if not text:
        return []

    # ---- 一级拆分：保留分隔符以便重新拼接 ----
    primary_parts = PRIMARY_PUNCT.split(text)
    sentences = []
    for part in primary_parts:
        p = part.strip()
        if not p:
            continue
        if PRIMARY_PUNCT.fullmatch(part):
            # 分隔符追加到上一个句子末尾
            if sentences:
                sentences[-1] += part
        else:
            sentences.append(p)

    # ---- 二级拆分：对超长句子在逗号处拆分 ----
    split_sentences = []
    for sent in sentences:
        if len(sent) <= MAX_SENTENCE_LENGTH:
            split_sentences.append(sent)
        else:
            parts = SECONDARY_PUNCT.split(sent)
            buf = ""
            for part in parts:
                p = part.strip()
                if not p:
                    continue
                if SECONDARY_PUNCT.fullmatch(part):
                    buf += part
                else:
                    if buf and len(buf) + len(p) > MAX_SENTENCE_LENGTH:
                        if buf:
                            split_sentences.append(buf)
                        buf = p
                    else:
                        buf += p
            if buf:
                split_sentences.append(buf)

    # ---- 合并过短片段 ----
    merged = []
    for sent in split_sentences:
        if merged and len(merged[-1]) < MIN_SENTENCE_LENGTH:
            merged[-1] += sent
        else:
            merged.append(sent)

    return [s.strip() for s in merged if s.strip()]

# ---------- 全局组件 ----------
server_pool = None
latent_cache: Dict[str, Dict[str, bytes]] = {}
MODEL_SAMPLE_RATE: int = 0

# ---------- 生命周期 ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global server_pool, MODEL_SAMPLE_RATE
    from nanovllm_voxcpm import VoxCPM

    logger.info(f"加载模型: {MODEL_PATH}")
    server_pool = VoxCPM.from_pretrained(
        MODEL_PATH,
        devices=[0],
        max_num_seqs=16,              # 建议根据GPU显存提高并发数，才能真正并行
        gpu_memory_utilization=0.4,   # 这组参数设置，实际占用显存 14GB
        max_model_len=1024,
        inference_timesteps=8        # 减少去噪步数，提升推理速度
    )
    await server_pool.wait_for_ready()
    logger.info("模型就绪，开始预热...")

    try:
        model_info = await server_pool.get_model_info()
        feat_dim = model_info["feat_dim"]
        sample_rate = model_info["sample_rate"]
        MODEL_SAMPLE_RATE = sample_rate
        silence = np.zeros(int(1 * sample_rate), dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, silence, sample_rate, format="wav")
        wav_bytes = buf.getvalue()
        ref_lat = await server_pool.encode_latents(wav_bytes, "wav")
        async for _ in server_pool.generate(
            target_text="预热",
            ref_audio_latents=ref_lat,
            cfg_value=2.0,
            max_generate_length=100,
        ):
            pass
        logger.info("预热完成")
    except Exception as e:
        logger.warning(f"预热失败: {e}")

    yield
    logger.info("正在优雅关闭TTS模型服务...")
    if server_pool is not None:
        try:
            await server_pool.stop()
            logger.info("TTS模型服务已优雅关闭")
        except Exception as e:
            logger.warning(f"TTS模型服务关闭异常: {e}")
    latent_cache.clear()
    server_pool = None

app = FastAPI(title="VoxCPM2 Streaming TTS", version=__version__, lifespan=lifespan)

# ---------- 工具函数 ----------
async def _get_or_create_cache(username: str, ref_path: str, prompt_text: Optional[str]) -> dict:
    if username in latent_cache:
        logger.info(f"缓存命中 — 用户: {username}")
        return latent_cache[username]

    logger.info(f"缓存未命中，构建新缓存 — 用户: {username}")
    if not os.path.isfile(ref_path):
        raise HTTPException(status_code=400, detail=f"参考音频不存在: {ref_path}")

    with open(ref_path, "rb") as f:
        wav_bytes = f.read()

    ref_lat = await server_pool.encode_latents(wav_bytes, "wav")
    prompt_lat = ref_lat if prompt_text is not None else None

    cache_entry = {"ref": ref_lat, "prompt": prompt_lat}
    latent_cache[username] = cache_entry
    return cache_entry

def _resample_if_needed(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav
    duration = len(wav) / orig_sr
    new_len = int(round(duration * target_sr))
    return resample(wav, new_len)

async def _generate_one_sentence(
    sentence: str,
    cache: dict,
    gen_params: dict,
    model_sr: int,
    idx: int,
    username: str,
) -> dict:
    """
    单句生成协程，返回包含音频、RTF、索引的字典
    """
    start = time.perf_counter()
    chunks = []

    # 构建本句的生成参数（复制一份，避免并发污染）
    local_kwargs = gen_params.copy()
    local_kwargs["target_text"] = sentence
    local_kwargs["ref_audio_latents"] = cache["ref"]

    if cache["prompt"] is not None and "prompt_text" in gen_params:
        local_kwargs["prompt_latents"] = cache["prompt"]
        local_kwargs["prompt_text"] = gen_params["prompt_text"]

    async for chunk in server_pool.generate(**local_kwargs):
        chunks.append(chunk)

    wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    elapsed = time.perf_counter() - start

    # 重采样
    # wav = _resample_if_needed(wav, model_sr, TARGET_SAMPLE_RATE)

    duration = len(wav) / TARGET_SAMPLE_RATE if len(wav) > 0 else 0.0
    rtf = elapsed / duration if duration > 0 else float("inf")

    logger.info(
        f"第{idx + 1}句合成: \"{sentence[:30]}...\", 时长{duration:.2f}s, 推理{elapsed:.2f}s, RTF={rtf:.4f}",
    )

    return {
        "index": idx,
        "wav": wav,
        "rtf": rtf,
        "duration": duration,
    }

# ---------- 核心生成端点 ----------
@app.post("/tts")
async def tts(request: TTSRequest, raw_request: Request):
    """
    并发处理所有分句，合并后返回完整 WAV 音频
    """
    if server_pool is None:
        raise HTTPException(status_code=503, detail="模型未就绪")

    # 1. 拆句
    sentences = split_text(request.text)
    if not sentences:
        sentences = [request.text.strip()]

    # 2. 获取音色缓存
    cache = await _get_or_create_cache(
        request.username,
        request.reference_audio_path,
        request.prompt_text_content,
    )

    model_sr = MODEL_SAMPLE_RATE

    # 3. 准备共享的生成参数（不含具体句子文本）
    gen_params = {
        "cfg_value": request.cfg_value,
        "max_generate_length": 500,
    }
    if request.prompt_text_content and cache["prompt"] is not None:
        gen_params["prompt_text"] = request.prompt_text_content

    # 4. 为每个句子添加 instruction 前缀
    processed_sentences = []
    for raw_sentence in sentences:
        if request.instruction:
            processed_sentences.append(f"({request.instruction}){raw_sentence}")
        else:
            processed_sentences.append(raw_sentence)

    # 5. 并发执行所有生成任务，并保持顺序
    tasks = [
        _generate_one_sentence(
            sentence=proc_sent,
            cache=cache,
            gen_params=gen_params,
            model_sr=model_sr,
            idx=i,
            username=request.username,
        )
        for i, proc_sent in enumerate(processed_sentences)
    ]

    # 可设置 return_exceptions=True 以捕获单句失败情况
    results = await asyncio.gather(*tasks, return_exceptions=False)

    # 6. 按原始顺序拼接音频
    results.sort(key=lambda x: x["index"])
    all_wav = [r["wav"] for r in results if r["wav"].size > 0]
    if not all_wav:
        raise HTTPException(status_code=500, detail="所有句子生成失败")

    merged_wav = np.concatenate(all_wav)

    # 7. 准备本地存储目录
    user_dir = os.path.join(OUTPUT_BASE_DIR, request.username)
    os.makedirs(user_dir, exist_ok=True)

    # 8. 保存合并文件
    timestamp = int(time.time())
    filename = f"merged_{timestamp}.wav"
    filepath = os.path.join(user_dir, filename)
    sf.write(filepath, merged_wav, TARGET_SAMPLE_RATE, format="WAV", subtype="PCM_16")

    # 9. 计算整体 RTF
    total_duration = sum(r["duration"] for r in results)
    total_rtf = sum(r["rtf"] * r["duration"] for r in results) / total_duration if total_duration > 0 else 0.0

    logger.info(
        f"合并完成: {len(results)}句, 总时长{total_duration:.2f}s, 总RTF={total_rtf:.4f}, 保存至: {filepath}"
    )

    # 10. 返回文件路径与元信息
    return {
        "file_path": filepath,
        "sentence_count": len(results),
        "total_rtf": round(total_rtf, 4),
        "sample_rate": TARGET_SAMPLE_RATE,
    }

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": server_pool is not None}

# ---------- 主入口 ----------
if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("TTS_HOST", "0.0.0.0"),
        port=int(os.environ.get("TTS_PORT", "8003")),
    )
