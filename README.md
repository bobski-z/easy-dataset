# AI亲情陪护系统

基于大语言模型、语音合成和数字人技术的智能陪护系统，实现从语音输入到数字人视频输出的完整交互流程。

## 项目简介

AI亲情陪护系统是一款面向家庭场景的智能交互应用，通过语音识别、自然语言对话、语音合成和数字人视频生成技术，为用户提供拟人化的AI陪护体验。

## 功能特性

- **语音识别**：支持本地ASR服务，将用户语音实时转换为文本
- **智能对话**：基于本地大语言模型，内置"老李头"北京大爷角色系统提示词
- **语音合成**：基于VoxCPM模型，支持流式输出和音色克隆
- **数字人生成**：基于SoulX-FlashHead模型，生成与语音同步的数字人视频
- **流式传输**：采用SSE和MSE技术，支持实时视频流播放

## 项目结构

```
ai-companion/
├── client/                      # 前端应用
│   ├── index.html              # Web界面（HTML/CSS/JavaScript）
│   ├── ui.py                    # Flask代理服务器
│   └── README.md               # 客户端详细文档
│
├── server/                      # 后端服务
│   ├── config/                  # 配置模块
│   ├── modules/                 # 业务模块
│   │   ├── asr.py              # 语音识别
│   │   ├── llm.py              # 大语言模型
│   │   ├── tts.py              # 文本转语音
│   │   ├── digital_person.py   # 数字人视频生成
│   │   └── SoulX-FlashHead/   # 数字人模型
│   ├── run_server.py           # 服务启动入口
│   └── README.md               # 服务端详细文档
│
└── dependency/                  # 依赖组件
    └── nanovllm-voxcpm/        # VoxCPM推理引擎
        ├── nanovllm_voxcpm/    # 核心库
        ├── deployment/          # 部署服务
        ├── tests/              # 单元测试
        ├── example.py          # 使用示例
        ├── ARCHITECTURE.md     # 架构文档
        └── README.md           # VoxCPM详细文档
```

## 技术架构

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Client    │────▶│   Server    │────▶│  LLM/vLLM   │
│  (Browser)  │◀────│  (FastAPI)  │◀────│             │
└─────────────┘     └──────┬──────┘     └─────────────┘
      SSE/MSE              │
                          │
              ┌───────────┼───────────┐
              ▼           ▼           ▼
         ┌────────┐  ┌────────┐  ┌────────────┐
         │  ASR   │  │  TTS   │  │ Digital    │
         │        │  │(VoxCPM)│  │ Person     │
         └────────┘  └────────┘  └────────────┘
```

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.7+ (用于TTS和数字人生成)
- FFmpeg (用于视频合成)
- NVIDIA GPU with sufficient VRAM

### 依赖安装

```bash
# 安装基础依赖
pip install fastapi uvicorn loguru openai requests flask

# 安装PyTorch
pip install torch torchvision torchaudio

# 安装ASR依赖 (根据ASR服务需求)
# 安装LLM依赖 (根据LLM服务需求)

# 安装ffmpeg
# Windows: 下载ffmpeg并添加到PATH
# Ubuntu: apt install ffmpeg
```

### 配置说明

1. **服务端配置** (`server/config/config.py`)

```python
API_HOST = "0.0.0.0"
API_PORT = 20261
API_PREFIX = "/chat"

LOCALASR_HOST = "localhost"
LOCALASR_PORT = 8001

LOCAL_LLM_MODEL = "agent_llm"
LOCAL_LLM_URL = "http://localhost:8002/v1"
LOCAL_LLM_KEY = "EMPTY"
```

2. **客户端配置** (`client/ui.py`)

```python
BACKEND_URL = "http://localhost:20261"
API_PREFIX = "/chat"
```

### 启动服务

1. 启动ASR服务（独立部署）

2. 启动LLM服务（使用vLLM，独立部署）

3. 启动后端服务
```bash
cd server
python run_server.py
```

4. 启动前端服务
```bash
cd client
python ui.py
```

5. 访问 `http://127.0.0.1:5000`

## 核心模块

### 语音识别 (ASR)

支持调用本地ASR服务进行语音转文本，需要配合Qwen3-ASR等模型部署。

### 大语言模型 (LLM)

基于agent_llm模型，提供智能对话能力。内置"老李头"北京大爷角色系统提示词，支持流式输出。

### 语音合成 (TTS)

基于VoxCPM/VoxCPM2模型，支持：
- 流式音频生成
- 音色克隆
- 中文语音合成

详情见 `dependency/nanovllm-voxcpm/`

### 数字人视频生成

基于SoulX-FlashHead模型，支持：
- 音频驱动的数字人视频生成
- fMP4格式流式输出
- 与TTS并行执行

## API接口

### 文件上传

```
POST /chat/upload
```

请求格式：`multipart/form-data`

请求参数：
- `username` (string): 用户名
- `user_image` (file): 用户图像文件
- `sample_audio` (file): 用户语音样本文件

响应：JSON，包含上传结果和文件路径，包含ASR识别文本

### 流式聊天接口（fMP4流式版本）

```
POST /chat/chat_streaming
```

请求格式：`multipart/form-data`

请求参数：
- `username` (string): 用户名
- `audio` (file): 用户语音输入文件

响应：SSE流，包含fMP4 boxes（init + media），前端以Media Source Extensions方式追加播放

### 视频回放接口

```
GET /chat/video/{username}/{filename}
```

功能：获取用户生成的完整视频文件

响应：`video/mp4` 视频文件流

### 健康检查

```
GET /chat/health
```

## 开发指南

### VoxCPM推理引擎

详见 `dependency/nanovllm-voxcpm/README.md` 和 `ARCHITECTURE.md`

### 添加新模型

1. 在 `server/modules/` 添加新的模型模块
2. 在 `server/config/config.py` 中添加配置项
3. 在 `run_server.py` 中集成新模块

## 许可证

本项目涉及多个组件，各组件许可证详见各自目录。

## 相关项目

- [nano-vllm-voxcpm](dependency/nanovllm-voxcpm/) - VoxCPM推理引擎
- [SoulX-FlashHead](server/modules/SoulX-FlashHead/) - 数字人模型
