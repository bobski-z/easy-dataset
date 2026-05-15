#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
数字人视频生成模块

功能说明：
    本模块提供数字人视频生成功能，通过调用SoulX-FlashHead模型实现。
    根据用户参考图像和语音音频，生成与语音同步的数字人说话视频。
    该模块是AI亲情陪护系统的核心组件之一，负责将TTS合成的语音转换为
    数字人视频输出。

主要功能：
    - load_model: 加载数字人模型
    - warmup: 模型预热
    - generate_streaming_video: 生成流式视频（SSE返回）
    - generate_streaming_video_segmented: 生成分段流式视频
    - generate_mp4_stream: 生成fMP4格式视频流
    - AsyncFMP4Encoder: 异步fMP4编码器
    - shutdown_executor: 关闭执行器

技术架构：
    - 核心模型: SoulX-FlashHead
    - 推理模式: 本地推理（线程池异步）
    - 视频格式: fMP4 (fragmented MP4)
    - 支持流式输出，供前端MSE播放

依赖配置：
    - SOULX_ROOT: SoulX-FlashHead模型根目录
    - CKPT_DIR: 模型检查点目录
    - WAV2VEC_DIR: Wav2Vec模型目录
    - MODEL_TYPE: 模型类型
    - USE_FACE_CROP: 是否使用人脸裁剪
    - RANDOM_SEED: 随机种子
    - CHUNKS_PER_SEGMENT: 每段的chunk数

性能指标：
    - 支持RTF（实时因子）性能监控
    - 支持异步流式生成，降低延迟

使用示例：
    from server.modules.digital_person import load_model, warmup, generate_streaming_video_segmented

    load_model()
    warmup()
    async for box_type, box_data in generate_streaming_video_segmented(image_path, audio_data, username):
        # 处理视频片段

创建日期：2026-04-20
最后修改：2026-04-28
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

import asyncio
import base64
import copy
import datetime
import json
import os
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncGenerator, Optional

import librosa

import numpy as np
import torch
from loguru import logger

CURRENT_DIR = Path(__file__).resolve().parent
SERVER_ROOT = CURRENT_DIR.parent

sys.path.insert(0, str(SERVER_ROOT))
from config.config import (
    SOULX_ROOT, CKPT_DIR, WAV2VEC_DIR, MODEL_TYPE,
    USE_FACE_CROP, RANDOM_SEED, CHUNKS_PER_SEGMENT,
    DATA_VIDEO_DIR, DATA_TTS_DIR,
)

original_cwd = os.getcwd()
if SOULX_ROOT and os.path.exists(SOULX_ROOT):
    os.chdir(SOULX_ROOT)
    sys.path.insert(0, str(SOULX_ROOT))
    from flash_head.inference import get_pipeline, get_base_data, get_infer_params, get_audio_embedding, run_pipeline
    os.chdir(original_cwd)
else:
    logger.warning(f"SoulX-FlashHead 目录不存在: {SOULX_ROOT}，数字人功能将不可用")
    SOULX_ROOT = None
    get_pipeline = None
    get_base_data = None
    get_infer_params = None
    get_audio_embedding = None
    run_pipeline = None

pipeline = None
infer_params = None
executor = ThreadPoolExecutor(max_workers=2)


class AsyncFMP4Encoder:
    def __init__(self, fps: int, width: int, height: int, audio_path: str = None, start_time_offset: float = 0.0):
        self.fps = fps
        self.width = width
        self.height = height
        self.audio_path = audio_path   # TTS 音频文件路径，如果提供则混音
        self.start_time_offset = start_time_offset
        self.process = None
        self.stdout_queue = asyncio.Queue()
        self._stderr_task = None
        self._stdout_task = None

    async def start(self):
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}", "-r", str(self.fps), "-i", "pipe:0",
        ]
        if self.audio_path and os.path.exists(self.audio_path):
            cmd.extend(["-i", self.audio_path])
            cmd.extend(["-c:a", "aac", "-b:a", "128k", "-ar", "16000", "-ac", "1"])
        cmd.extend([
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
            "-bf", "0", "-g", "25", "-keyint_min", "25",
            "-pix_fmt", "yuv420p", "-crf", "23",
        ])
        if self.start_time_offset > 0:
            cmd.extend(["-output_ts_offset", str(self.start_time_offset)])
        cmd.extend([
            "-f", "mp4",
            # 改用 default_base_moof，确保首个分片包含 moov，且文件可播放
            "-movflags", "frag_keyframe+default_base_moof",
            "-flush_packets", "1", "-avioflags", "direct",
            "pipe:1",
        ])

        self.process = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        # 分别启动两个读取循环，避免阻塞
        self._stdout_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._log_stderr())

    async def _read_stdout(self):
        try:
            while True:
                data = await self.process.stdout.read(65536)
                if not data:
                    break
                await self.stdout_queue.put(data)
            await self.stdout_queue.put(None)
        except Exception as e:
            logger.error(f"FFmpeg stdout reader error: {e}")
            await self.stdout_queue.put(None)

    async def _log_stderr(self):
        try:
            while True:
                line = await self.process.stderr.readline()
                if not line:
                    break
                line_str = line.decode().strip()
                if line_str:
                    logger.debug(f"FFmpeg: {line_str}")
        except Exception:
            pass

    async def write_frame(self, frame_np: np.ndarray):
        if self.process is None or self.process.stdin.is_closing():
            raise RuntimeError("FFmpeg 未运行")
        self.process.stdin.write(frame_np.tobytes())
        await self.process.stdin.drain()

    async def flush(self):
        """关闭 stdin，通知 FFmpeg 视频流结束"""
        if self.process and not self.process.stdin.is_closing():
            self.process.stdin.close()
            await self.process.stdin.wait_closed()

    async def read_output(self) -> bytes:
        try:
            data = await asyncio.wait_for(self.stdout_queue.get(), timeout=0.01)
            return data if data is not None else b""
        except asyncio.TimeoutError:
            return b""

    async def close(self):
        """优雅关闭进程，等待所有输出被读取"""
        # 1. 关闭 stdin，告诉 FFmpeg 不再有视频帧输入
        await self.flush()
        # 2. 等待 FFmpeg 处理完所有数据并退出
        if self.process:
            await self.process.wait()
        # 3. 取消后台任务
        if self._stderr_task:
            self._stderr_task.cancel()
        if self._stdout_task:
            self._stdout_task.cancel()


def load_model():
    global pipeline, infer_params
    if SOULX_ROOT is None:
        raise RuntimeError("SoulX-FlashHead 目录不存在，无法加载模型")
    if pipeline is None:
        logger.info(f"Loading SoulX-FlashHead model from {CKPT_DIR} ...")
        pipeline = get_pipeline(world_size=1, ckpt_dir=CKPT_DIR, model_type=MODEL_TYPE, wav2vec_dir=WAV2VEC_DIR)
        infer_params = get_infer_params()
        logger.info("SoulX-FlashHead model loaded.")
    return pipeline, infer_params


def warmup():
    if pipeline is None or infer_params is None:
        return
    logger.info("Starting SoulX model warmup...")
    sr = infer_params["sample_rate"]
    fps = infer_params["tgt_fps"]
    fn = infer_params["frame_num"]
    mfn = infer_params["motion_frames_num"]
    cad = infer_params["cached_audio_duration"]
    cl = int(sr * cad)
    aei = int(cad * fps)
    asi = aei - fn
    ex_img = os.path.join(SOULX_ROOT, "examples/girl.png")
    if not os.path.exists(ex_img):
        logger.warning(f"Warmup image not found: {ex_img}")
        return
    try:
        get_base_data(pipeline, cond_image_path_or_dir=ex_img, base_seed=RANDOM_SEED, use_face_crop=USE_FACE_CROP)
        dummy = np.zeros(cl, dtype=np.float32)
        emb = get_audio_embedding(pipeline, dummy, asi, aei)
        res = run_pipeline(pipeline, emb)
        logger.info(f"Warmup done, frames: {res.shape[0]}")
    except Exception as e:
        logger.warning(f"Warmup failed: {e}")


async def generate_mp4_stream(
    cond_image: str,
    audio_file_path: str,          # TTS 生成的音频文件路径（用于驱动数字人和混入视频流）
    start_time_offset: float = 0.0,
    save_video_path: Optional[str] = None
) -> AsyncGenerator[tuple[str, bytes], None]:
    """
    生成包含音频轨道的 fMP4 流。
    :param cond_image: 参考图像路径
    :param audio_file_path: TTS 合成的音频文件（wav/mp3等），用于驱动动画且最终混入视频
    :param start_time_offset: 视频起始时间偏移
    :param save_video_path: 可选，将输出的视频数据保存到文件
    """
    if pipeline is None or infer_params is None:
        raise RuntimeError("SoulX model not loaded. Call load_model() first.")

    sr = infer_params["sample_rate"]
    fps = infer_params["tgt_fps"]
    fn = infer_params["frame_num"]
    mfn = infer_params["motion_frames_num"]
    osl = fn - mfn
    sl = osl if osl >= 1 else 1
    cad = infer_params["cached_audio_duration"]

    encoder = None
    video_file = None
    try:
        if save_video_path:
            os.makedirs(os.path.dirname(save_video_path), exist_ok=True)
            video_file = open(save_video_path, "wb")

        # 读取 TTS 音频用于驱动数字人
        speech_array, _ = librosa.load(audio_file_path, sr=sr, mono=True)
        oal = len(speech_array)
        oad = oal / sr
        tfn = round(oal * fps / sr)          # 期望的总帧数
        # 确保至少生成一帧
        tfn = max(tfn, 1)
        fw = 0

        hsll = sl * sr // fps                 # 每个音频切片的样本数
        # 若音频长度不是 hsll 的整数倍，尾部补零，但补零也会生成额外的帧
        rem = len(speech_array) % hsll
        if rem:
            speech_array = np.pad(speech_array, (0, hsll - rem))
        slices = speech_array.reshape(-1, hsll)

        get_base_data(pipeline, cond_image_path_or_dir=cond_image, base_seed=RANDOM_SEED, use_face_crop=USE_FACE_CROP)

        enc_init = False
        h = w = None
        cl = int(sr * cad)
        adq = deque([0.0] * cl, maxlen=cl)
        aei = int(cad * fps)
        asi = aei - fn
        loop = asyncio.get_running_loop()
        init_sent = False

        for audio_slice in slices:
            rf = tfn - fw
            if rf <= 0:
                break
            adq.extend(audio_slice.tolist())
            aa = np.array(adq, dtype=np.float32)
            emb = await loop.run_in_executor(executor, get_audio_embedding, pipeline, aa, asi, aei)
            vt = await loop.run_in_executor(executor, run_pipeline, pipeline, emb)
            nf = vt[mfn:]
            if len(nf) > rf:
                nf = nf[:rf]

            if not enc_init and len(nf) > 0:
                sf = nf[0].cpu().numpy()
                h, w = sf.shape[0], sf.shape[1]
                # 传入音频文件路径，使 FFmpeg 输出带音频的 MP4
                encoder = AsyncFMP4Encoder(fps=fps, width=w, height=h, audio_path=audio_file_path, start_time_offset=start_time_offset)
                await encoder.start()
                enc_init = True
                logger.info(f"fMP4 encoder started with audio, {w}x{h}, offset: {start_time_offset}s")

            if enc_init:
                for ft in nf:
                    await encoder.write_frame(ft.cpu().numpy().astype(np.uint8))
                    fw += 1
                # 读取已经编码好的数据并发送
                while True:
                    d = await encoder.read_output()
                    if not d:
                        break
                    if not init_sent:
                        yield ("init", d)
                        init_sent = True
                    else:
                        yield ("media", d)
                    if video_file:
                        video_file.write(d)
                await asyncio.sleep(0)

        # ---- 修复尾部缺失：强制刷新编码器并等待所有输出 ----
        if enc_init:
            # 关闭视频输入流，FFmpeg 会输出剩余数据
            await encoder.flush()
            # 持续读取直到队列为空且进程退出
            while True:
                d = await encoder.read_output()
                if not d:
                    # 检查进程是否还在运行（可能还在处理）
                    if encoder.process.returncode is not None:
                        break
                    await asyncio.sleep(0.02)
                    continue
                if not init_sent:
                    yield ("init", d)
                    init_sent = True
                else:
                    yield ("media", d)
                if video_file:
                    video_file.write(d)

        logger.info(f"视频生成完成: 帧={fw}, 预期={tfn}, 音频={oad:.3f}s")
    finally:
        if encoder:
            await encoder.close()
        if video_file:
            video_file.close()


async def check_digital_person_service():
    return pipeline is not None


async def generate_streaming_video_segmented(
    image_path: str,
    audio_file_path: str,
    username: str = "default",
    start_time_offset: float = 0.0,
    save_video_path: Optional[str] = None
):
    """
    生成流式视频分片，可选保存完整视频文件（含音频）
    """
    image_path = os.path.abspath(image_path)
    async for box_type, box_data in generate_mp4_stream(image_path, audio_file_path, start_time_offset, save_video_path):
        yield (box_type, box_data)


async def generate_idle_video(
    image_path: str,
    username: str,
    duration: float = 5.0,
) -> Optional[str]:
    """
    为用户生成一段约5秒的"倾听/思考"状态空闲视频。
    使用参考图片 + 近无声音频作为输入，模型会产生自然的呼吸/微表情动作。
    返回保存路径，失败返回 None。
    """
    if pipeline is None or infer_params is None:
        logger.warning("SoulX model not loaded, skipping idle video generation")
        return None

    try:
        sr = infer_params["sample_rate"]  # 16000
        # 创建近无声WAV文件（极小幅度噪声，让模型产生自然微动作）
        num_samples = int(sr * duration)
        # 使用极小幅度的高斯噪声（幅度约1e-4），近似静音但非完全零
        np.random.seed(RANDOM_SEED)
        silent_audio = np.random.randn(num_samples).astype(np.float32) * 1e-4

        idle_dir = DATA_TTS_DIR / username
        idle_dir.mkdir(parents=True, exist_ok=True)
        wav_path = idle_dir / "idle_audio.wav"

        with wave.open(str(wav_path), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sr)
            # 转换为 int16 格式写入
            audio_int16 = np.clip(silent_audio, -1, 1).astype(np.int16)
            wf.writeframes(audio_int16.tobytes())

        # 视频保存路径
        video_dir = DATA_VIDEO_DIR / username
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = str(video_dir / "idle.mp4")

        # 复用 generate_mp4_stream 生成视频
        async for box_type, box_data in generate_mp4_stream(
            cond_image=image_path,
            audio_file_path=str(wav_path),
            start_time_offset=0.0,
            save_video_path=video_path,
        ):
            pass  # 数据已保存到 save_video_path

        if Path(video_path).exists():
            logger.info(f"Idle video generated: {video_path}")
            return video_path
        else:
            logger.warning("Idle video file not found after generation")
            return None
    except Exception as e:
        logger.error(f"Failed to generate idle video for {username}: {e}")
        return None


def shutdown_executor():
    executor.shutdown(wait=True)