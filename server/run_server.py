#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
服务层主模块

功能说明：
    本模块是AI亲情陪护系统服务端的入口模块，负责整合ASR、LLM、TTS和数字人
    四个核心模块，构建完整的语音交互流程。用户通过本模块提供的API接口，
    可以实现从语音输入到数字人视频输出的完整交互体验。

主要功能：
    - 创建和管理FastAPI应用实例
    - 提供文件上传接口（/upload）
    - 提供聊天交互接口（/chat）
    - 提供流式聊天接口（/chat_streaming）
    - 管理应用生命周期和中间件配置

API接口说明：
    POST /chat/upload:
        上传用户图像和语音样本，用于后续的数字人生成
        参数：username, user_image, sample_audio
        返回：上传结果和文件路径

    POST /chat:
        核心聊天接口，实现语音到数字人视频的完整流程（串行版本）
        参数：username, audio（语音文件）
        返回：SSE流，包含数字人视频片段

    POST /chat_streaming:
        流式聊天接口，实现边说边播的效果（流水线并行版本）
        参数：username, audio（语音文件）
        返回：SSE流，包含实时生成的视频片段

    GET /chat/video/{username}/{video_name}:
        获取用户的完整视频文件
        参数：username, video_name
        返回：视频文件流

业务流程（/chat接口）：
    1. 接收用户语音输入
    2. ASR模块：语音识别，将语音转换为文本
    3. LLM模块：生成完整回复文本
    4. TTS模块：将文本转换为语音，获得音频文件路径
    5. 数字人模块：读取音频文件，生成视频
    6. 通过SSE流式返回视频片段

业务流程（/chat_streaming接口）：
    1. 接收用户语音输入
    2. ASR模块：语音识别，将语音转换为文本
    3. LLM模块：生成完整回复文本
    4. TTS模块：将文本转换为语音，获得音频文件路径
    5. 数字人模块：读取音频文件，生成分段fMP4视频流
    6. 通过SSE返回fMP4 boxes（init + media）
    7. 前端以MSE（Media Source Extensions）方式追加视频流并实时显示

接口差异说明：
    - /chat: 串行处理，返回普通视频片段的base64编码
    - /chat_streaming: 串行处理，返回fMP4格式视频流，支持前端MSE实时播放

分句规则：
    1. 先按句号类标点（。！？；）进行一级分句
    2. 对超过 MAX_SENTENCE_LENGTH（30字符）的句子，在逗号处进行二级分句
    3. 按顺序合并：当前累积片段少于 MIN_SENTENCE_LENGTH（10字符）时，与下一句合并

技术特点：
    - 使用异步处理提高并发性能
    - 支持SSE流式传输，实时返回视频片段
    - 流水线并行处理，边说边播
    - 集成CORS中间件，支持跨域访问
    - 统一的异常处理和日志记录
    - 支持RTF（实时因子）性能监控

依赖模块：
    - server.modules.asr: 语音识别模块
    - server.modules.llm: 大语言模型模块
    - server.modules.tts: 文本转语音模块
    - server.modules.digital_person: 数字人视频生成模块
    - server.config.config: 配置参数

启动方式：
    python run_server.py

创建日期：2026-04-20
最后修改：2026-04-30
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _version import __version__, __author__

import os
import uvicorn
import datetime
import json
import base64
import asyncio
import subprocess
import time
import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from loguru import logger

from config.config import (
    API_HOST, API_PORT, API_PREFIX,
    DATA_UPLOAD_DIR, DATA_VIDEO_DIR, DATA_TTS_DIR,
)
from modules.asr import recognize_speech
from modules.llm import (
    chat as llm_chat,
    onboard_get_question,
    onboard_extract_info,
    onboard_complete_message,
    recognize_image_gender,
    generate_character_summary,
    append_and_manage_context,
    session_end_update,
)
from modules.tts import text_to_speech, text_to_speech_streaming_sentences
from modules.character_db import (
    get_character,
    get_chat_context,
    is_character_complete,
    next_missing_field,
    get_missing_fields,
    get_missing_wizard_fields,
    save_character,
    save_character_field,
    save_user_media,
    get_user_media,
    update_chat_context,
    get_character_summary,
)
from modules.digital_person import (
    load_model as load_digital_person_model,
    warmup as warmup_digital_person,
    shutdown_executor,
    generate_streaming_video_segmented,
    generate_idle_video,
)
from starlette.responses import FileResponse

# 移除默认的 sink（可选，如果不移除会同时输出 DEBUG 到控制台）
logger.remove()  # 移除所有已添加的 sink

# 添加新的 sink，只接受 INFO 及以上级别
logger.add(sys.stderr, level="INFO")

# 对话日志：记录用户输入与LLM回复到独立文件，按日期滚动
LOG_DIR = Path(__file__).parent.parent / "logs" / "conversation"
logger.add(
    LOG_DIR / "{time:YYYY-MM-DD}_conversation.log",
    level="INFO",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {message}",
    filter=lambda record: record["extra"].get("conv", False),
    enqueue=True,
    rotation="00:00",
    retention="7 days",
    encoding="utf-8",
)

user_prompt_content = {}

# 全局状态变量
tts_process = None
digital_person_available = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理器

    功能说明：
        在应用启动时执行初始化操作，依次启动TTS服务、加载数字人模型并预热。
        如果TTS或数字人加载失败，仅显示错误，不终止程序。
    """
    global tts_process, digital_person_available

    logger.info("===== 应用启动：AI亲情陪护系统服务端 =====")
    logger.info(f"===== 应用版本：v{__version__}  =====")
    logger.info("按 Ctrl+C 退出服务器")

    tts_process = None
    digital_person_available = False

    # 1. 启动 TTS 服务 (api-nanovllm-voxcpm)
    logger.info("正在启动TTS服务...")
    tts_module_path = Path(__file__).resolve().parent / "modules" / "api-nanovllm-voxcpm.py"
    tts_host = os.environ.get("TTS_HOST", "0.0.0.0")
    tts_port = int(os.environ.get("TTS_PORT", "8003"))

    tts_process = subprocess.Popen(
        [
            sys.executable,
            str(tts_module_path),
        ],
        env={
            **os.environ,
            "TTS_HOST": tts_host,
            "TTS_PORT": str(tts_port),
        },
        # 不捕获stdout/stderr，让TTS日志直接输出便于调试
    )

    # 等待TTS服务就绪（通过health接口检查）
    tts_url = f"http://{tts_host}:{tts_port}/health"
    max_wait_seconds = 180
    start_time = time.time()
    tts_ready = False
    health_ok = False

    async with httpx.AsyncClient() as client:
        while time.time() - start_time < max_wait_seconds:
            try:
                response = await client.get(tts_url, timeout=2.0)
                if response.status_code == 200:
                    health_ok = True
                    data = response.json()
                    if data.get("model_loaded"):
                        tts_ready = True
                        logger.info(f"TTS服务已就绪 (端口 {tts_port})")
                        break
            except (httpx.ConnectError, httpx.TimeoutException):
                pass
            await asyncio.sleep(1.0)

    if not tts_ready:
        elapsed = int(time.time() - start_time)
        if health_ok:
            logger.error(
                f"TTS服务已启动但模型未在 {elapsed}秒内加载完成，"
                f"请检查GPU显存和模型路径"
            )
        else:
            logger.error(
                f"TTS服务未在 {elapsed}秒内响应，"
                f"请检查端口 {tts_port} 是否被占用、依赖是否安装"
            )
        # 仅显示错误，不终止程序
        tts_process.terminate()
        try:
            tts_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            tts_process.kill()
            tts_process.wait(timeout=3)
        tts_process = None
        logger.warning("TTS服务启动失败，相关功能将不可用")

    # 2. 加载数字人模型
    logger.info("正在加载数字人模型...")
    try:
        load_digital_person_model()
        warmup_digital_person()
        digital_person_available = True
        logger.info("数字人模型加载并预热完成")
    except Exception as e:
        logger.error(f"数字人模型加载失败: {e}")
        logger.warning("数字人功能将不可用")
        digital_person_available = False

    yield

    # 3. 关闭所有服务
    if tts_process:
        logger.info("正在关闭TTS服务...")
        tts_process.terminate()
        try:
            tts_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            logger.warning("TTS服务未响应terminate信号，强制终止...")
            tts_process.kill()
            tts_process.wait(timeout=3)
        except Exception as e:
            logger.warning(f"TTS服务关闭异常: {e}")
        logger.info("TTS服务已关闭")

    if digital_person_available:
        logger.info("正在关闭数字人模型...")
        shutdown_executor()
    logger.info("===== 应用关闭 =====")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5000",
        "http://127.0.0.1:5000",
    ],
    allow_origin_regex=r"http://(\d+\.){3}\d+:5000",
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "Accept"],
    allow_credentials=False,
)


@app.post(f"{API_PREFIX}/upload")
async def upload_file(
    username: str = Form(...),
    user_image: UploadFile = File(...),
    sample_audio: UploadFile = File(...),
):
    """
    上传用户图像和语音样本

    参数说明：
        username (str): 用户名，用于区分不同用户的文件
        user_image (UploadFile): 用户图像文件
        sample_audio (UploadFile): 用户语音样本文件

    返回值：
        dict: 包含上传结果消息和文件路径，以及ASR识别文本

    异常：
        HTTPException: 文件保存失败时抛出

    文件命名规则：
        图像：{username}_image.{原文件扩展名}
        音频：{username}_audio.{原文件扩展名}
        文本：{username}_text.txt
    """
    global user_prompt_content

    user_upload_dir = DATA_UPLOAD_DIR / f"{username}"
    os.makedirs(user_upload_dir, exist_ok=True)

    image_filename = f"{username}_image.{user_image.filename.split('.')[-1]}"
    image_path = os.path.join(user_upload_dir, image_filename)
    logger.info(f"Saving image to {image_path}")
    with open(image_path, "wb") as f:
        f.write(await user_image.read())

    audio_filename = f"{username}_audio.{sample_audio.filename.split('.')[-1]}"
    audio_path = os.path.join(user_upload_dir, audio_filename)
    with open(audio_path, "wb") as f:
        f.write(await sample_audio.read())

    # 调用ASR模型将语音转换为文本
    text_content = ""
    try:
        text_content = await recognize_speech(audio_path)
        user_prompt_content[username] = text_content
        # 保存文本到文件
        text_filename = f"{username}_text.txt"
        text_path = os.path.join(user_upload_dir, text_filename)
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(text_content)
        logger.info(f"ASR识别成功，文本已保存到: {text_path}")
    except Exception as e:
        logger.error(f"ASR识别失败: {e}")
        # ASR失败不影响上传，继续返回成功，但文本为空

    # 保存路径信息到数据库
    save_user_media(username, image_path, audio_path)
    logger.info(f"用户 {username} 媒体路径已保存到数据库")

    # 调用LLM识别图片中的人物性别
    try:
        gender = await recognize_image_gender(image_path)
        if gender:
            save_character_field(username, "gender", gender)
            logger.info(f"用户 {username} 性别已更新: {gender}")
    except Exception as e:
        logger.error(f"图片性别识别失败: {e}")
        # 识别失败不影响上传，继续返回成功

    return {
        "message": "上传成功",
        "image_path": image_path,
        "audio_path": audio_path,
        "text_content": text_content,
        "character_complete": is_character_complete(username),
    }


# @app.post(f"{API_PREFIX}/chat")
# async def chat(audio: UploadFile = File(...), username: str = Form(...)):
#     """
#     核心聊天接口（串行版本）

#     功能说明：
#         实现从语音输入到数字人视频输出的完整交互流程。通过调用ASR、LLM、
#         TTS和数字人四个模块，生成与用户语音同步的数字人说话视频。

#     参数说明：
#         audio (UploadFile): 用户语音输入文件
#         username (str): 用户名，用于定位用户的参考图像和音频样本

#     返回值：
#         StreamingResponse: SSE流，包含数字人视频片段的base64编码数据

#     异常：
#         HTTPException: 各处理阶段失败时抛出，详细错误信息包含阶段名称

#     处理流程：
#         1. 保存用户语音文件
#         2. ASR识别语音
#         3. LLM生成回复
#         4. TTS合成语音
#         5. 数字人生成视频
#         6. SSE流式返回视频片段
#     """
#     try:
#         user_upload_dir = DATA_UPLOAD_DIR / f"{username}"
#         os.makedirs(user_upload_dir, exist_ok=True)
#         timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
#         audio_filename = f"{username}_chat_{timestamp}.wav"
#         audio_path = os.path.join(user_upload_dir, audio_filename)
#         with open(audio_path, "wb") as f:
#             f.write(await audio.read())
#         text_filename = f"{username}_text.txt"
#         text_path = os.path.join(user_upload_dir, text_filename)
#         with open(text_path, "r", encoding="utf-8") as f:
#             user_prompt_content[username] = f.read()
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"音频保存失败: {str(e)}")

#     try:
#         absolute_audio_path = os.path.abspath(audio_path)
#         user_text = await recognize_speech(absolute_audio_path)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"ASR处理失败: {str(e)}")

#     try:
#         reply_text = await llm_chat(user_text, username)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"LLM处理失败: {str(e)}")

#     try:
#         audio_sample_files = [f for f in os.listdir(user_upload_dir) if f.startswith(f"{username}_audio")]
#         if not audio_sample_files:
#             raise HTTPException(status_code=404, detail="未找到用户的音频示例文件")
#         audio_sample_path = os.path.join(user_upload_dir, audio_sample_files[0])
#         absolute_audio_sample_path = os.path.abspath(audio_sample_path)
#         text_filename = f"{username}_text.txt"
#         text_path = os.path.join(user_upload_dir, text_filename)
#         with open(text_path, "r", encoding="utf-8") as f:
#             text_content = f.read()

#         tts_audio_path = await text_to_speech(reply_text, absolute_audio_sample_path, username)
#         tts_audio_absolute_path = os.path.abspath(tts_audio_path)
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"TTS处理失败: {str(e)}")

#     try:
#         image_files = [f for f in os.listdir(user_upload_dir) if f.startswith(f"{username}_image")]
#         if not image_files:
#             raise HTTPException(status_code=404, detail="未找到用户的图片文件")
#         image_path = os.path.join(user_upload_dir, image_files[0])

#         video_generator = await generate_streaming_video(image_path, tts_audio_absolute_path, username)
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"数字人生成失败: {str(e)}")

#     return StreamingResponse(
#         video_generator,
#         media_type="text/event-stream",
#         headers={
#             "Cache-Control": "no-cache",
#             "Connection": "keep-alive",
#             "Access-Control-Allow-Origin": "*",
#         }
#     )


@app.post(f"{API_PREFIX}/chat_streaming")
async def chat_streaming_endpoint(
    audio: UploadFile = File(None),
    text: str = Form(None),
    username: str = Form(...),
):
    """
    流式聊天接口（音视频同步版本）
    流程：
      1. ASR -> LLM -> TTS（若直接传入文字，跳过ASR）
      2. 生成带音频的视频流（fMP4）
      3. 同时保存到临时文件，该文件即为完整带音频的 MP4
      4. SSE 流式发送视频分片
      5. 结束时发送 final_video 路径回放
    """
    user_text = None
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    user_upload_dir = DATA_UPLOAD_DIR / f"{username}"

    if text:
        user_text = text
    elif audio:
        try:
            # 1. 保存用户语音文件
            os.makedirs(user_upload_dir, exist_ok=True)
            audio_filename = f"{username}_chat_{timestamp}.wav"
            audio_path = os.path.join(user_upload_dir, audio_filename)
            with open(audio_path, "wb") as f:
                f.write(await audio.read())
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"音频保存失败: {str(e)}")

        try:
            # 2. ASR识别
            absolute_audio_path = os.path.abspath(audio_path)
            user_text = await recognize_speech(absolute_audio_path)
            logger.info(f"ASR识别结果: {user_text}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"ASR处理失败: {str(e)}")
    else:
        raise HTTPException(status_code=400, detail="必须提供音频或文字")

    try:
        # 3. LLM生成回复
        logger.info(
            f"── 用户 [{username}] 输入: {user_text}",
            conv=True,
        )
        llm_result = await llm_chat(user_text, username)
        reply_text = llm_result.get("content", "")
        reply_instruct = llm_result.get("instruct", "")
        logger.info(f"LLM回复: {reply_text[:50]}..., instruct: {reply_instruct}")
        logger.info(
            f"── LLM [{username}] 回复: {reply_text}",
            conv=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM处理失败: {str(e)}")

    # 更新聊天上下文（累积追加，超过5轮后LLM归纳）
    try:
        await append_and_manage_context(username, user_text, reply_text)
    except Exception as e:
        logger.warning(f"更新聊天上下文失败: {e}")

    try:
        # 4. TTS 合成语音
        audio_sample_files = [f for f in os.listdir(user_upload_dir) if f.startswith(f"{username}_audio")]
        if not audio_sample_files:
            raise HTTPException(status_code=404, detail="未找到用户的音频示例文件")
        audio_sample_path = os.path.join(user_upload_dir, audio_sample_files[0])
        absolute_audio_sample_path = os.path.abspath(audio_sample_path)

        tts_audio_path = await text_to_speech(reply_text, absolute_audio_sample_path, username,
                                                instruction=reply_instruct)
        tts_audio_absolute_path = os.path.abspath(tts_audio_path)
        logger.info(f"TTS音频文件路径: {tts_audio_absolute_path}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS处理失败: {str(e)}")

    try:
        # 5. 获取用户图片
        image_files = [f for f in os.listdir(user_upload_dir) if f.startswith(f"{username}_image")]
        if not image_files:
            raise HTTPException(status_code=404, detail="未找到用户的图片文件")
        absolute_image_path = os.path.abspath(os.path.join(user_upload_dir, image_files[0]))

        # 兜底：如果空闲视频尚未生成，后台触发
        idle_video_path = DATA_VIDEO_DIR / username / "idle.mp4"
        if not idle_video_path.exists():
            asyncio.create_task(generate_idle_video(absolute_image_path, username))

        # 6. 生成数字人视频，并流式返回
        video_dir = os.path.join(DATA_VIDEO_DIR, username)
        os.makedirs(video_dir, exist_ok=True)
        final_video_path = os.path.join(video_dir, f"final_{timestamp}.mp4")

        async def video_stream_generator():
            async for box_type, box_data in generate_streaming_video_segmented(
                absolute_image_path,
                tts_audio_absolute_path,
                username,
                start_time_offset=0.0,
                save_video_path=final_video_path
            ):
                # box_type: "init" 或 "media"
                yield f"data: {json.dumps({'type': box_type, 'data': base64.b64encode(box_data).decode()})}\n\n".encode()
            # 发送完成事件，只传递文件名（相对路径）
            filename = os.path.basename(final_video_path)
            yield f"data: {json.dumps({'type': 'complete', 'video_filename': filename})}\n\n".encode()

        return StreamingResponse(
            video_stream_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"视频生成失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"视频生成失败: {str(e)}")


@app.get(f"{API_PREFIX}/video/{{username}}/{{video_name}}")
async def get_video(username: str, video_name: str):
    """
    获取用户的完整视频文件

    参数说明：
        username (str): 用户名
        video_name (str): 视频文件名

    返回值：
        FileResponse: 视频文件
    """
    # 视频保存在 DATA_VIDEO_DIR / username 下
    video_path = DATA_VIDEO_DIR / username / video_name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="视频文件不存在")
    return FileResponse(video_path, media_type="video/mp4", filename=video_name)


@app.get(f"{API_PREFIX}/image/{{username}}")
async def get_user_image(username: str):
    """获取用户上传的人物图片"""
    user_upload_dir = DATA_UPLOAD_DIR / username
    if not user_upload_dir.exists():
        raise HTTPException(status_code=404, detail="用户文件不存在")
    image_files = [f for f in os.listdir(user_upload_dir) if f.startswith(f"{username}_image")]
    if not image_files:
        raise HTTPException(status_code=404, detail="未找到图片文件")
    image_path = os.path.join(user_upload_dir, image_files[0])
    absolute_image_path = os.path.abspath(image_path)
    # 安全检查：确保文件在上传目录内
    if not absolute_image_path.startswith(os.path.abspath(str(user_upload_dir))):
        raise HTTPException(status_code=400, detail="非法文件路径")
    ext = image_files[0].split(".")[-1].lower()
    media_type_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "gif": "image/gif", "webp": "image/webp"}
    return FileResponse(absolute_image_path, media_type=media_type_map.get(ext, "image/jpeg"))


@app.get(f"{API_PREFIX}/idle-video/{{username}}")
async def get_idle_video(username: str):
    """获取用户的空闲待机视频"""
    video_path = DATA_VIDEO_DIR / username / "idle.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="空闲视频不存在")
    return FileResponse(
        str(video_path),
        media_type="video/mp4",
        filename="idle.mp4",
        headers={"Content-Disposition": 'inline; filename="idle.mp4"'}
    )


@app.get(f"{API_PREFIX}/character/{{username}}")
async def get_character_endpoint(username: str):
    """获取人物档案数据（用于向导预填充）"""
    character = get_character(username)
    return character if character else {}


# ──────────────────────────────────────────────
# WebSocket 连接管理
# ──────────────────────────────────────────────
# 跟踪已连接的客户端
_active_connections: dict = {}

# 跟踪身份采集中当前待回答的字段 {username: field}
_onboarding_active_field: dict = {}

# 跟踪每个字段的提取失败次数 {username: {field: count}}
_onboarding_extract_fail_count: dict = {}


@app.websocket("/ws/{username}")
async def websocket_endpoint(websocket: WebSocket, username: str):
    """
    WebSocket 连接管理端点

    功能说明：
        - 客户端连接后，服务端检查该用户是否已完成身份特征完善
        - 返回当前状态给客户端
        - 当身份采集完成时，主动推送完成消息

    参数说明：
        websocket: WebSocket 连接对象
        username (str): 用户名

    消息格式：
        连接建立后发送:
        - {"status": "onboarding", "next_field": "name", "missing_fields": [...]}
        - {"status": "ready"}

        身份采集完成后推送:
        - {"status": "onboarding_complete"}
    """
    await websocket.accept()
    _active_connections[username] = websocket
    logger.info(f"WebSocket 连接建立: {username}")

    try:
        if is_character_complete(username):
            # 用户已完成采集，生成并打印人物整体特征描述
            character = None
            try:
                character = get_character(username)
            except Exception as e:
                logger.warning(f"获取用户 {username} 人物档案失败: {e}")

            if character:
                asyncio.create_task(generate_character_summary(username, character))

                # 检查并触发待机视频生成
                try:
                    user_upload_dir = DATA_UPLOAD_DIR / username
                    if user_upload_dir.exists():
                        image_files = [f for f in os.listdir(user_upload_dir) if f.startswith(f"{username}_image")]
                        if image_files:
                            absolute_image_path = os.path.abspath(os.path.join(user_upload_dir, image_files[0]))
                            idle_video_path = DATA_VIDEO_DIR / username / "idle.mp4"
                            if not idle_video_path.exists():
                                logger.info(f"触发待机视频生成: {username}")
                                asyncio.create_task(generate_idle_video(absolute_image_path, username))
                except Exception as e:
                    logger.warning(f"检查待机视频失败 [{username}]: {e}")

            else:
                logger.info(f"用户 {username} 人物档案为空")

            await websocket.send_json({"status": "ready"})
            logger.info(f"用户 {username} 已完成身份特征，可直接对话")
        else:
            missing = get_missing_wizard_fields(username)
            field = next_missing_field(username)
            media = get_user_media(username)
            has_resources = bool(media.get("image_path") and media.get("audio_path"))
            await websocket.send_json({
                "status": "onboarding",
                "next_field": field,
                "missing_fields": missing,
                "has_resources": has_resources,
            })
            logger.info(f"用户 {username} 需要完善身份特征，缺失: {missing}，资源已上传: {has_resources}")

        # 保持连接，等待客户端消息
        while True:
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                msg_type = msg.get("type")
                if msg_type == "ping":
                    await websocket.send_json({"type": "pong"})
                elif msg_type == "check_status":
                    if is_character_complete(username):
                        await websocket.send_json({"status": "ready"})
                    else:
                        missing = get_missing_wizard_fields(username)
                        field = next_missing_field(username)
                        media = get_user_media(username)
                        has_res = bool(media.get("image_path") and media.get("audio_path"))
                        await websocket.send_json({
                            "status": "onboarding",
                            "next_field": field,
                            "missing_fields": missing,
                            "has_resources": has_res,
                        })
            except json.JSONDecodeError:
                logger.warning(f"WebSocket 消息解析失败: {data}")
    except WebSocketDisconnect:
        logger.info(f"WebSocket 连接断开: {username}")
        # 注释：会话结束更新（上下文归纳+人物特征提取）对后续对话质量帮助不大，暂时关闭
        # try:
        #     await session_end_update(username)
        # except Exception as e:
        #     logger.warning(f"会话结束处理失败 [{username}]: {e}")
    except Exception as e:
        logger.error(f"WebSocket 错误 [{username}]: {e}")
    finally:
        _active_connections.pop(username, None)


async def notify_onboarding_complete(username: str):
    """
    通过 WebSocket 通知客户端身份特征采集已完成
    """
    ws = _active_connections.get(username)
    if ws:
        try:
            await ws.send_json({"status": "onboarding_complete"})
            logger.info(f"已通知用户 {username} 身份特征采集完成")
        except Exception as e:
            logger.error(f"WebSocket 通知失败 [{username}]: {e}")


# ──────────────────────────────────────────────
# 角色属性保存接口（前端向导使用）
# ──────────────────────────────────────────────
@app.post(f"{API_PREFIX}/save_character_attrs")
async def save_character_attrs(username: str = Form(...), attrs: str = Form(...)):
    """保存角色设定并生成人物描述"""
    data = json.loads(attrs)
    allowed_keys = {"age", "occupation", "relationship", "personality", "accent"}
    filtered = {k: v for k, v in data.items() if k in allowed_keys}
    if "age" in filtered:
        filtered["age"] = int(filtered["age"])

    save_character(username, **filtered)
    logger.info(f"用户 {username} 保存角色属性: {filtered}")

    # 生成人物描述（已自动保存到数据库）
    try:
        character = get_character(username)
        summary = await generate_character_summary(username, character)
        result = {
            "message": "保存成功",
            "character_description": summary or "角色设定已完成",
            "character_complete": is_character_complete(username),
        }
    except Exception as e:
        logger.error(f"生成人物描述失败: {e}")
        summary, _ = get_character_summary(username)
        result = {
            "message": "保存成功",
            "character_description": summary or "角色设定已完成",
            "character_complete": is_character_complete(username),
        }

    # 角色完整且空闲视频不存在时，后台触发空闲视频生成
    if is_character_complete(username):
        idle_video_path = DATA_VIDEO_DIR / username / "idle.mp4"
        if not idle_video_path.exists():
            media = get_user_media(username)
            image_path = media.get("image_path", "") if media else ""
            if image_path:
                asyncio.create_task(generate_idle_video(image_path, username))

    return result


# ──────────────────────────────────────────────
# 身份特征完善接口（已注释 - 改用前端向导）
# ──────────────────────────────────────────────
# @app.post(f"{API_PREFIX}/onboarding_start")
# async def onboarding_start_endpoint(username: str = Form(...)):
#     """
#     启动身份特征完善 - 数字人提出第一个问题
#
#     功能说明：
#         用户上传图片音频后，调用此接口让数字人开始提问。
#         服务端随机选择一个缺失字段，生成自然问题，
#         通过 TTS + 数字人视频流返回。
#
#     返回值：
#         StreamingResponse: SSE视频流 + 提问字段事件
#     """
#     user_upload_dir = DATA_UPLOAD_DIR / f"{username}"
#
#     if is_character_complete(username):
#         raise HTTPException(status_code=400, detail="身份特征已完成")
#
#     # 检查必要文件
#     audio_sample_files = [f for f in os.listdir(user_upload_dir)
#                           if f.startswith(f"{username}_audio")]
#     image_files = [f for f in os.listdir(user_upload_dir)
#                    if f.startswith(f"{username}_image")]
#     if not audio_sample_files:
#         raise HTTPException(status_code=404, detail="请先上传音频样本")
#     if not image_files:
#         raise HTTPException(status_code=404, detail="请先上传图片")
#
#     try:
#         # 随机选择一个缺失字段并生成问题
#         field = next_missing_field(username)
#         if not field:
#             raise HTTPException(status_code=400, detail="身份特征已完成")
#         _onboarding_active_field[username] = field
#         _onboarding_extract_fail_count.pop(username, None)
#         reply_text = await onboard_get_question(field, username)
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"LLM处理失败: {str(e)}")
#
#     try:
#         audio_sample_path = os.path.join(user_upload_dir, audio_sample_files[0])
#         absolute_audio_sample_path = os.path.abspath(audio_sample_path)
#         prompt_text = user_prompt_content.get(username, "")
#         tts_audio_path = await text_to_speech(
#             reply_text, absolute_audio_sample_path, username,
#             prompt_text_content=prompt_text,
#         )
#         tts_audio_absolute_path = os.path.abspath(tts_audio_path)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"TTS处理失败: {str(e)}")
#
#     try:
#         absolute_image_path = os.path.abspath(
#             os.path.join(user_upload_dir, image_files[0]))
#         timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
#         video_dir = os.path.join(DATA_VIDEO_DIR, username)
#         os.makedirs(video_dir, exist_ok=True)
#         final_video_path = os.path.join(video_dir, f"final_{timestamp}.mp4")
#
#         async def video_stream_generator():
#             async for box_type, box_data in generate_streaming_video_segmented(
#                 absolute_image_path,
#                 tts_audio_absolute_path,
#                 username,
#                 start_time_offset=0.0,
#                 save_video_path=final_video_path,
#             ):
#                 yield f"data: {json.dumps({'type': box_type, 'data': base64.b64encode(box_data).decode()})}\n\n".encode()
#
#             filename = os.path.basename(final_video_path)
#             yield f"data: {json.dumps({'type': 'complete', 'video_filename': filename})}\n\n".encode()
#             yield f"data: {json.dumps({'type': 'onboarding_field', 'field': field})}\n\n".encode()
#             # 推送当前进度信息
#             current_missing = get_missing_fields(username)
#             yield f"data: {json.dumps({'type': 'onboarding_progress', 'missing_fields': current_missing})}\n\n".encode()
#
#         return StreamingResponse(
#             video_stream_generator(),
#             media_type="text/event-stream",
#             headers={
#                 "Cache-Control": "no-cache",
#                 "Connection": "keep-alive",
#                 "Access-Control-Allow-Origin": "*",
#             },
#         )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"视频生成失败: {str(e)}")


# @app.post(f"{API_PREFIX}/onboarding_chat")
# async def onboarding_chat_endpoint(
#     audio: UploadFile = File(...),
#     username: str = Form(...),
# ):
#     """
#     身份特征完善对话接口
#
#     功能说明：
#         接收用户语音回答，ASR识别后提取对应字段信息，保存后生成下一个问题的
#         数字人视频流返回。当所有字段采集完成时，生成完成问候语。
#
#     处理流程：
#         1. 保存音频并ASR识别
#         2. 获取当前待采集字段
#         3. LLM从用户回答中提取信息
#         4. 保存信息到数据库
#         5. 检查是否还有缺失字段
#         6. 如有：生成下一个自然问题 → TTS → 数字人视频流
#         7. 如无：生成完成问候语 → TTS → 数字人视频流
#         8. SSE推送视频流 + onboarding状态事件
#     """
#     user_upload_dir = DATA_UPLOAD_DIR / f"{username}"
#     timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
#
#     try:
#         # 1. 保存音频
#         audio_filename = f"{username}_onboard_{timestamp}.wav"
#         audio_path = os.path.join(user_upload_dir, audio_filename)
#         with open(audio_path, "wb") as f:
#             f.write(await audio.read())
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"音频保存失败: {str(e)}")
#
#     try:
#         # 2. ASR识别
#         absolute_audio_path = os.path.abspath(audio_path)
#         user_text = await recognize_speech(absolute_audio_path)
#         logger.info(f"身份采集 ASR识别: {user_text}")
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"ASR处理失败: {str(e)}")
#
#     try:
#         # 3. 获取待采集字段并提取信息
#         just_saved_field = None
#         field = _onboarding_active_field.get(username) or next_missing_field(username)
#         if not field:
#             reply_text = await onboard_complete_message(username)
#             is_complete = True
#         else:
#             extracted = await onboard_extract_info(user_text, field, username)
#             logger.info(f"提取字段 [{field}]: {extracted}")
#
#             # 判断提取是否成功
#             extract_failed = not extracted or extracted == "未提及"
#
#             if is_character_complete(username):
#                 reply_text = await onboard_complete_message(username)
#                 is_complete = True
#                 _onboarding_active_field.pop(username, None)
#                 _onboarding_extract_fail_count.pop(username, None)
#             elif extract_failed:
#                 # 累计失败次数
#                 if username not in _onboarding_extract_fail_count:
#                     _onboarding_extract_fail_count[username] = {}
#                 fail_c = _onboarding_extract_fail_count[username].get(field, 0) + 1
#
#                 if fail_c >= 2:
#                     # 连续两遍都没提取到，填"无"跳过
#                     logger.info(f"字段 [{field}] 提取失败 {fail_c} 次，自动填写'无'")
#                     save_character_field(username, field, "无")
#                     just_saved_field = field
#                     _onboarding_extract_fail_count[username].pop(field, None)
#
#                     if is_character_complete(username):
#                         reply_text = await onboard_complete_message(username)
#                         is_complete = True
#                         _onboarding_active_field.pop(username, None)
#                         _onboarding_extract_fail_count.pop(username, None)
#                     else:
#                         next_field = next_missing_field(username)
#                         _onboarding_active_field[username] = next_field
#                         reply_text = await onboard_get_question(next_field, username)
#                         is_complete = False
#                 else:
#                     # 第一次失败，换个问法再问同一个字段
#                     _onboarding_extract_fail_count[username][field] = fail_c
#                     _onboarding_active_field[username] = field
#                     reply_text = await onboard_get_question(field, username, is_retry=True)
#                     is_complete = False
#             else:
#                 # 提取成功，清除该字段失败计数
#                 if username in _onboarding_extract_fail_count:
#                     _onboarding_extract_fail_count[username].pop(field, None)
#                 just_saved_field = field
#                 next_field = next_missing_field(username)
#                 _onboarding_active_field[username] = next_field
#                 reply_text = await onboard_get_question(next_field, username)
#                 is_complete = False
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"身份采集 LLM 处理失败: {e}")
#         raise HTTPException(status_code=500, detail=f"LLM处理失败: {str(e)}")
#
#     try:
#         # 4. TTS合成语音
#         audio_sample_files = [f for f in os.listdir(user_upload_dir)
#                               if f.startswith(f"{username}_audio")]
#         if not audio_sample_files:
#             raise HTTPException(status_code=404, detail="未找到用户的音频示例文件")
#         audio_sample_path = os.path.join(user_upload_dir, audio_sample_files[0])
#         absolute_audio_sample_path = os.path.abspath(audio_sample_path)
#
#         prompt_text = user_prompt_content.get(username, "")
#         tts_audio_path = await text_to_speech(
#             reply_text, absolute_audio_sample_path, username,
#             prompt_text_content=prompt_text,
#         )
#         tts_audio_absolute_path = os.path.abspath(tts_audio_path)
#         logger.info(f"TTS音频文件路径: {tts_audio_absolute_path}")
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"TTS处理失败: {str(e)}")
#
#     try:
#         # 5. 获取用户图片
#         image_files = [f for f in os.listdir(user_upload_dir)
#                        if f.startswith(f"{username}_image")]
#         if not image_files:
#             raise HTTPException(status_code=404, detail="未找到用户的图片文件")
#         absolute_image_path = os.path.abspath(
#             os.path.join(user_upload_dir, image_files[0]))
#
#         # 6. 生成数字人视频并流式返回
#         video_dir = os.path.join(DATA_VIDEO_DIR, username)
#         os.makedirs(video_dir, exist_ok=True)
#         final_video_path = os.path.join(video_dir, f"final_{timestamp}.mp4")
#
#         async def video_stream_generator():
#             async for box_type, box_data in generate_streaming_video_segmented(
#                 absolute_image_path,
#                 tts_audio_absolute_path,
#                 username,
#                 start_time_offset=0.0,
#                 save_video_path=final_video_path,
#             ):
#                 yield f"data: {json.dumps({'type': box_type, 'data': base64.b64encode(box_data).decode()})}\n\n".encode()
#
#             filename = os.path.basename(final_video_path)
#             yield f"data: {json.dumps({'type': 'complete', 'video_filename': filename})}\n\n".encode()
#
#             if is_complete:
#                 yield f"data: {json.dumps({'type': 'onboarding_complete'})}\n\n".encode()
#                 await notify_onboarding_complete(username)
#             elif just_saved_field:
#                 current_missing = get_missing_fields(username)
#                 yield f"data: {json.dumps({'type': 'onboarding_progress', 'missing_fields': current_missing})}\n\n".encode()
#
#         return StreamingResponse(
#             video_stream_generator(),
#             media_type="text/event-stream",
#             headers={
#                 "Cache-Control": "no-cache",
#                 "Connection": "keep-alive",
#                 "Access-Control-Allow-Origin": "*",
#             },
#         )
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"视频生成失败: {e}")
#         import traceback
#         logger.error(traceback.format_exc())
#         raise HTTPException(status_code=500, detail=f"视频生成失败: {str(e)}")


import signal
import sys
from uvicorn import Config

if __name__ == "__main__":
    # 注册信号处理器：捕获 SIGINT/SIGTERM，静默退出避免 traceback
    def _graceful_exit(signum, _frame):
        sig_name = signal.Signals(signum).name
        logger.info(f"收到 {sig_name} 信号，正在优雅关闭服务器...")
        sys.exit(0)

    signal.signal(signal.SIGINT, _graceful_exit)
    signal.signal(signal.SIGTERM, _graceful_exit)

    config = Config(
        app,
        host=API_HOST,
        port=API_PORT,
        timeout_graceful_shutdown=10,  # 优雅关闭超时10秒，确保lifespan清理执行
    )
    server = uvicorn.Server(config)
    server.run()
