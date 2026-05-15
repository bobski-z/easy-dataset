#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI亲情陪护系统 - 客户端代理服务器

功能说明：
    - 前端页面服务：提供HTML5用户界面
    - 请求转发：将前端请求转发到后端服务
    - 流式代理：支持视频流的实时传输
    - 错误处理：完善的异常处理和日志记录

技术栈：
    - Flask：轻量级Web框架
    - requests：HTTP客户端
    - threading：线程管理
    - webbrowser：自动打开浏览器

文件结构：
    - client/
      ├── index.html    # 前端页面
      ├── ui.py         # Flask代理服务器
      └── README.md     # 项目文档

创建日期：2026-04-20
最后更新：2026-04-22
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _version import __version__, __author__

import threading
import webbrowser
from flask import Flask, request, send_from_directory, Response
from loguru import logger
import requests  # 用于转发请求到后端 server.py

# 后端 API 地址（假设 server.py 运行在 5001 端口）
BACKEND_URL = "http://172.18.4.227:20261"
API_PREFIX = "/chat"                           # 与 config.py 中的 API_PREFIX 保持一致（若无则为空字符串）

app = Flask(__name__, static_folder='static')

# ---------- 静态页面 ----------
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

# ---------- 转发上传请求 ----------
@app.route('/proxy/upload', methods=['POST'])
def proxy_upload():
    """将前端上传的文件转发到后端的 /upload 接口"""
    username = request.form.get('username', 'user001')
    # 确保两个文件都存在
    if 'user_image' not in request.files or 'sample_audio' not in request.files:
        return "Missing user_image or sample_audio", 400
    user_image = request.files['user_image']
    sample_audio = request.files['sample_audio']

    try:
        files = {
            'user_image': (user_image.filename, user_image.stream, user_image.mimetype),
            'sample_audio': (sample_audio.filename, sample_audio.stream, sample_audio.mimetype)
        }
        data = {'username': username}
        resp = requests.post(f"{BACKEND_URL}{API_PREFIX}/upload", data=data, files=files)
        return resp.content, resp.status_code
    except Exception as e:
        return str(e), 500

# ---------- 转发语音对话请求（流式转发视频流）----------
@app.route('/proxy/chat', methods=['POST'])
def proxy_chat():
    """将录音音频转发到后端 /chat，并流式返回视频数据"""
    username = request.form.get('username', 'user001')
    audio_file = request.files.get('audio')
    if not audio_file:
        return "Missing audio", 400

    try:
        files = {'audio': (audio_file.filename, audio_file.stream, audio_file.mimetype)}
        data = {'username': username}
        
        # 发送流式请求到后端
        resp = requests.post(f"{BACKEND_URL}{API_PREFIX}/chat", 
                           data=data, files=files, stream=True)
        
        def generate():
            for chunk in resp.iter_content(chunk_size=8192):
                yield chunk

        return Response(generate(), 
                      content_type=resp.headers.get('content-type', 'text/event-stream'),
                      headers={
                          'Cache-Control': 'no-cache',
                          'Connection': 'keep-alive',
                          'Access-Control-Allow-Origin': '*'
                      })

    except Exception as e:
        logger.error(f"聊天转发失败: {e}")
        return str(e), 500


@app.route('/proxy/chat_streaming', methods=['POST'])
def proxy_chat_streaming():
    """将录音音频转发到后端 /chat_streaming，并流式返回视频数据"""
    username = request.form.get('username', 'user001')
    audio_file = request.files.get('audio')
    if not audio_file:
        return "Missing audio", 400

    try:
        files = {'audio': (audio_file.filename, audio_file.stream, audio_file.mimetype)}
        data = {'username': username}

        # 发送流式请求到后端
        resp = requests.post(f"{BACKEND_URL}{API_PREFIX}/chat_streaming",
                           data=data, files=files, stream=True)

        def generate():
            for chunk in resp.iter_content(chunk_size=8192):
                yield chunk

        return Response(generate(),
                      content_type=resp.headers.get('content-type', 'text/event-stream'),
                      headers={
                          'Cache-Control': 'no-cache',
                          'Connection': 'keep-alive',
                          'Access-Control-Allow-Origin': '*'
                      })

    except Exception as e:
        logger.error(f"流式聊天转发失败: {e}")
        return str(e), 500


@app.route('/proxy/onboarding_chat', methods=['POST'])
def proxy_onboarding_chat():
    """将录音音频转发到后端 /onboarding_chat，并流式返回视频数据"""
    username = request.form.get('username', 'user001')
    audio_file = request.files.get('audio')
    if not audio_file:
        return "Missing audio", 400

    try:
        files = {'audio': (audio_file.filename, audio_file.stream, audio_file.mimetype)}
        data = {'username': username}

        resp = requests.post(f"{BACKEND_URL}{API_PREFIX}/onboarding_chat",
                           data=data, files=files, stream=True)

        def generate():
            for chunk in resp.iter_content(chunk_size=8192):
                yield chunk

        return Response(generate(),
                      content_type=resp.headers.get('content-type', 'text/event-stream'),
                      headers={
                          'Cache-Control': 'no-cache',
                          'Connection': 'keep-alive',
                          'Access-Control-Allow-Origin': '*'
                      })

    except Exception as e:
        logger.error(f"身份采集转发失败: {e}")
        return str(e), 500


@app.route('/proxy/onboarding_start', methods=['POST'])
def proxy_onboarding_start():
    """转发身份特征完善启动请求"""
    username = request.form.get('username', 'user001')

    try:
        data = {'username': username}
        resp = requests.post(f"{BACKEND_URL}{API_PREFIX}/onboarding_start",
                           data=data, stream=True)

        def generate():
            for chunk in resp.iter_content(chunk_size=8192):
                yield chunk

        return Response(generate(),
                      content_type=resp.headers.get('content-type', 'text/event-stream'),
                      headers={
                          'Cache-Control': 'no-cache',
                          'Connection': 'keep-alive',
                          'Access-Control-Allow-Origin': '*'
                      })

    except Exception as e:
        logger.error(f"身份采集启动转发失败: {e}")
        return str(e), 500

@app.route('/proxy/video/<username>/<filename>', methods=['GET'])
def proxy_video(username, filename):
    """将视频文件请求转发到后端"""
    try:
        video_url = f"{BACKEND_URL}{API_PREFIX}/video/{username}/{filename}"
        logger.info(f"Proxying video request to {video_url}")
        resp = requests.get(video_url, stream=True)
        if resp.status_code != 200:
            logger.error(f"Backend returned {resp.status_code} for {video_url}")
            return f"Backend error: {resp.status_code}", resp.status_code
        
        # 构造响应头，保留 Content-Length 以便浏览器正确识别文件大小
        headers = {
            'Content-Disposition': f'attachment; filename="{filename}"',
        }
        # 记录响应头中的 Content-Length，用于浏览器进度显示
        if 'content-length' in resp.headers:
            headers['Content-Length'] = resp.headers['content-length']
            logger.info(f"Content-Length: {headers['Content-Length']}")
        
        return Response(
            resp.iter_content(chunk_size=1024),
            status=resp.status_code,
            content_type=resp.headers.get('Content-Type', 'video/mp4'),
            headers=headers
        )
    except Exception as e:
        logger.exception("Error proxying video")
        return str(e), 500

# ---------- 启动浏览器 ----------
def open_browser():
    webbrowser.open_new('http://127.0.0.1:5000')

if __name__ == '__main__':
    # 启动后自动打开浏览器
    threading.Timer(1.0, open_browser).start()
    app.run(host='127.0.0.1', port=5000, debug=False)