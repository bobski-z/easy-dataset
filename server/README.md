# AI亲情陪护系统 - 服务端

## 项目简介

AI亲情陪护系统服务端是一个基于FastAPI的后端服务，整合了语音识别（ASR）、大语言模型（LLM）、文本转语音（TTS）和数字人视频生成等核心功能，实现从语音输入到数字人视频输出的完整交互流程。

## 功能特性

- **语音识别**：调用本地ASR服务，将用户语音转换为文本
- **智能对话**：使用本地vLLM服务器，生成AI回复
- **语音合成**：基于VoxCPM2模型，将文本转换为自然语音，支持音色克隆
- **数字人生成**：基于SoulX-FlashHead模型，生成与语音同步的数字人视频
- **流式传输**：支持SSE（Server-Sent Events）技术，实时返回视频片段
- **智能分句**：按标点分句，支持短句合并和长句拆分
- **性能监控**：支持RTF（实时因子）监控，衡量语音合成性能
- **模块化设计**：代码结构清晰，易于维护和扩展
- **模型预热**：应用启动时自动加载和预热模型，减少首次请求等待时间
- **fMP4流式输出**：`/chat_streaming`接口支持fMP4格式视频流，前端可通过MSE实时播放

## 项目结构

```
server/
├── config/            # 配置模块
│   ├── __init__.py
│   └── config.py      # 配置文件
├── modules/           # 业务模块
│   ├── __init__.py
│   ├── asr.py         # 语音识别模块
│   ├── llm.py         # 大语言模型模块
│   ├── tts.py         # 文本转语音模块
│   ├── digital_person.py  # 数字人视频生成模块
│   ├── SoulX-FlashHead/  # 数字人模型（SoulX-FlashHead）
│   └── VoxCPM/        # TTS模型（VoxCPM2）
├── data/              # 数据存储目录（运行时自动创建）
│   ├── tts/           # TTS生成的音频文件
│   ├── video/         # 数字人生成的视频文件
│   └── upload/        # 上传的用户资源
└── run_server.py      # 服务层主入口
```

## 快速开始

### 环境要求

- Python 3.10+
- FastAPI 0.100+
- Uvicorn 0.20+
- PyTorch 2.5.0+
- CUDA 11.7+（用于数字人生成和TTS）
- FFmpeg（用于视频合成）

### 依赖安装

```bash
# 安装基础依赖
pip install fastapi uvicorn loguru openai requests

# 安装数字人生成和TTS依赖
pip install torch torchvision torchaudio
pip install imageio librosa numpy soundfile

# 安装VoxCPM依赖
pip install transformers einops gradio inflect addict wetext modelscope datasets huggingface-hub pydantic tqdm simplejson sortedcontainers librosa matplotlib funasr spaces argbind safetensors

# 安装ffmpeg（用于视频合成）
# Windows: 下载ffmpeg并添加到PATH
# Ubuntu: apt install ffmpeg
# CentOS: yum install ffmpeg
```

### 配置说明

在 `config/config.py` 文件中配置各服务参数：

```python
# API服务配置
API_HOST = "0.0.0.0"  # 服务主机地址
API_PORT = 20261       # 服务端口
API_PREFIX = "/chat"   # API接口前缀

# 本地ASR服务配置
LOCALASR_HOST = "localhost"  # 本地ASR API服务地址
LOCALASR_PORT = 8001  # 本地ASR API服务端口

# 本地大语言模型配置
LOCAL_LLM_MODEL = "agent_llm"  # 大语言模型
LOCAL_LLM_URL = "http://localhost:8002/v1"  # LLM API地址
LOCAL_LLM_KEY = "EMPTY"  # LLM API密钥
```

**注意**：
- ASR服务需要单独部署，使用Qwen3-ASR模型
- LLM服务需要单独部署，使用本地vLLM服务器
- TTS模型会自动从Hugging Face Hub下载
- 数字人模型需要从SoulX-FlashHead项目获取

### 启动服务

```bash
# 启动主服务
python run_server.py
```

服务将在 `http://0.0.0.0:20261` 启动。启动过程中会自动加载和预热数字人和TTS模型。

## API接口文档

### 文件上传接口
- **接口地址**: `POST /chat/upload`
- **功能**: 上传用户图像和语音样本
- **参数**:
  - `username` (str): 用户名
  - `user_image` (file): 用户图像文件
  - `sample_audio` (file): 用户语音样本文件
- **返回**: 上传结果和文件路径，包含ASR识别文本

### 流式聊天接口（fMP4流式版本）
- **接口地址**: `POST /chat_streaming`
- **功能**: 流式聊天接口，以fMP4格式返回视频流，前端以MSE方式实时播放
- **参数**:
  - `username` (str): 用户名
  - `audio` (file): 用户语音输入文件
- **返回**: SSE流，包含fMP4 boxes（init + media），前端以Media Source Extensions方式追加播放

### 聊天交互接口（串行版本）
- **状态**: 已注释，当前未启用
- **接口地址**: `POST /chat`
- **说明**: 该接口代码存在于 `run_server.py` 中但已被注释。如需启用，取消 `run_server.py` 中第221行起的注释即可

### 视频回放接口
- **接口地址**: `GET /chat/video/{username}/{video_name}`
- **功能**: 获取用户的完整视频文件
- **参数**:
  - `username` (str): 用户名
  - `video_name` (str): 视频文件名
- **返回**: 视频文件流

## 工作流程

### fMP4流式版本（/chat_streaming接口）

1. **用户上传资源**：通过 `/upload` 接口上传图像和语音样本
2. **ASR识别文本**：自动将语音样本转换为文本并保存
3. **语音对话**：用户通过 `/chat_streaming` 接口发送语音
4. **ASR识别**：将用户语音转换为文本
5. **LLM生成回复**：基于对话上下文生成完整AI回复文本
6. **TTS语音合成**：将完整回复文本转换为语音，获得音频文件路径
7. **数字人生成**：读取音频文件，生成分段fMP4视频流
8. **流式传输**：通过SSE返回fMP4 boxes（init + media）
9. **前端播放**：以Media Source Extensions方式追加视频流并实时显示
10. **视频保存**：完整视频自动保存至服务器，支持后续回放

## 核心特性

### 模型预热
- 应用启动时自动加载和预热TTS和数字人模型
- 减少首次请求的等待时间

### 流式传输
- 使用SSE技术实时传输视频片段
- 支持边生成边播放，提升用户体验

### fMP4格式支持
- `/chat_streaming`接口返回fMP4格式视频流
- 支持前端Media Source Extensions实时播放
- 视频生成完成后自动保存完整MP4文件

### 智能分句
- 按主要标点符号进行一级分句
- 对长句（>30字符）在逗号处进行二级分句
- 短句（<5字符）自动合并，保持语意连贯

### 性能监控
- RTF（Real-Time Factor）实时因子监控
- RTF < 1: 实时合成（理想状态）
- RTF = 1: 刚好实时
- RTF > 1: 非实时，需要优化

### 视频合并与保存
- 自动将视频流保存为完整视频文件
- 支持后续回放和分享

### 错误处理
- 数字人API支持自动重试（最多3次）
- 指数退避策略，提高系统稳定性
- 详细的错误日志记录，便于排查问题

### 优雅关闭
- 支持Ctrl+C优雅关闭服务器
- 自动清理模型资源，避免内存泄漏

## 文件存储结构

```
server/data/
├── upload/           # 用户上传资源
│   └── {username}/
│       ├── {username}_image.jpg
│       ├── {username}_audio.wav
│       └── {username}_text.txt
├── tts/              # TTS生成的音频文件
│   └── {username}/
│       └── tts_{timestamp}.wav
└── video/            # 数字人生成的视频文件
    └── {username}/
        └── final_{timestamp}.mp4
```

## 故障排除

### 常见问题
1. **模型加载失败**：检查CUDA环境和模型文件路径
2. **视频生成失败**：确保FFmpeg已正确安装
3. **ASR识别失败**：检查ASR服务是否正常运行
4. **流式传输中断**：检查网络连接和服务器资源

### 日志查看
- 服务器启动时显示详细的状态信息
- 各模块操作均有详细的日志记录
- 可通过日志排查具体问题

## 使用指南

### 1. 准备工作

- 确保本地ASR服务已启动
- 确保本地LLM服务（vLLM）已启动
- 确保SoulX-FlashHead模型已下载并配置正确
- 首次启动时，VoxCPM2模型会从Hugging Face Hub自动下载

### 2. 上传用户资源

**API接口**：`POST /chat/upload`

**请求参数**：
- `username`：用户名
- `user_image`：用户参考图像（用于数字人生成）
- `sample_audio`：用户语音样本（用于TTS音色克隆）

**返回示例**：
```json
{
  "message": "上传成功",
  "image_path": "uploads/user001_image.jpg",
  "audio_path": "uploads/user001_audio.wav"
}
```

### 3. 语音对话

**API接口**：`POST /chat_streaming`

**请求参数**：
- `username`：用户名
- `audio`：用户语音文件（WAV格式）

**返回**：SSE流

**SSE事件格式**（`/chat_streaming`接口）：
```
data: {"type": "init", "data": "base64_encoded_init_box"}

data: {"type": "media", "data": "base64_encoded_media_box"}

data: {"type": "complete", "video_path": "data/video/user001/final_20260430_120000.mp4"}
```

**前端MSE播放说明**：
- 前端收到 `init` box 后，创建 `MediaSource` 并添加 `SourceBuffer`
- 后续收到 `media` box 后，追加到 `SourceBuffer` 中
- 视频自动播放，实现实时流式观看

## 技术实现

### 核心模块

1. **ASR模块**（asr.py）
   - 调用本地ASR服务
   - 支持语音文件识别

2. **LLM模块**（llm.py）
   - 调用本地vLLM服务器
   - 内置"老李头"北京大爷角色系统提示词
   - 支持情绪标签输出，供TTS引擎解析

3. **TTS模块**（tts.py）
   - 基于VoxCPM2模型实现本地TTS
   - 支持音色克隆和情感控制
   - 支持RTF性能监控

4. **数字人模块**（digital_person.py）
   - 基于SoulX-FlashHead模型
   - 支持流式视频生成（fMP4格式）
   - 实现音频-视频同步
   - 支持前端MSE实时播放

### 业务流程

1. **上传流程**：接收用户图像和语音样本 → 保存到本地 → 返回文件路径

2. **对话流程（流式版本）**：
   - 接收用户语音 → ASR识别 → LLM生成回复 → TTS合成语音 → 数字人生成fMP4视频流 → SSE流式返回（fMP4 boxes） → 前端MSE播放 → 保存完整视频

### 接口架构

#### /chat_streaming 接口（fMP4流式版本）
```
┌─────────┐     ┌─────────┐     ┌──────┐     ┌─────────────┐     ┌─────────┐
│   ASR   │ ──▶ │   LLM   │ ──▶ │ TTS  │ ──▶ │  数字人生成  │ ──▶ │ 前端MSE播放│
└─────────┘     └─────────┘     └──────┘     └─────────────┘     └─────────┘
                                                    │
                                                    ▼
                                              SSE流式返回
                                          (fMP4 boxes: init/media)
                                                    │
                                                    ▼
                                              保存完整视频
```

### 技术特点

- **异步处理**：使用FastAPI异步框架，提高并发性能
- **流式传输**：采用SSE技术，实时返回视频片段
- **fMP4格式支持**：`/chat_streaming`接口返回fMP4格式视频流，支持前端MSE实时播放
- **模块化设计**：清晰的代码结构，易于维护和扩展
- **异常处理**：统一的错误处理机制
- **日志记录**：使用Loguru实现完善的日志记录
- **模型预热**：应用启动时自动加载和预热模型，减少首次请求等待时间

## 依赖服务

| 服务 | 类型 | 地址 | 说明 |
|------|------|------|------|
| ASR | 本地服务 | http://localhost:8001 | 本地语音识别服务 |
| LLM | 本地服务 | http://localhost:8002 | vLLM大语言模型服务 |
| TTS | 本地模型 | VoxCPM2 | 基于VoxCPM2的文本转语音模型 |
| 数字人 | 本地模型 | SoulX-FlashHead | 数字人视频生成模型 |

## 故障排查

### 常见问题

1. **模型加载失败**：
   - 检查SoulX-FlashHead模型路径是否正确，CUDA是否可用
   - 检查网络连接，确保VoxCPM2模型能够从Hugging Face Hub下载

2. **ASR识别失败**：
   - 检查本地ASR服务是否启动，端口配置是否正确

3. **LLM调用失败**：
   - 检查本地vLLM服务是否启动，URL配置是否正确

4. **TTS合成失败**：
   - 检查VoxCPM2模型是否下载成功
   - 检查音频样本文件是否存在且格式正确

5. **视频生成失败**：
   - 检查ffmpeg是否安装，音频文件格式是否正确
   - 检查用户图像文件是否存在且格式正确

### 日志查看

服务启动后，日志会输出到控制台，包含以下信息：
- 模型加载状态
- API请求处理
- 错误信息

## 版本历史

- **v3.3** (2026-04-30)：
  - 完善 `/chat_streaming` 接口实现，支持fMP4格式视频流输出
  - 实现视频生成完成后自动保存完整视频文件
  - 更新接口返回格式，增加complete事件携带视频路径

- **v3.2** (2026-04-28)：
  - 重构 `/chat_streaming` 接口，支持fMP4格式视频流输出
  - 实现前端MSE（Media Source Extensions）实时播放
  - 新增RTF（实时因子）性能监控
  - 优化LLM流式生成，使用AsyncOpenAI客户端
  - 优化数字人API错误处理，支持自动重试

- **v3.1**：
  - 集成VoxCPM2模型，实现本地TTS功能
  - 优化模型加载和预热机制
  - 修改数字人视频存储路径为 `server/data/video/(username)`

- **v3.0**：模块化重构，将业务逻辑拆分到独立模块

- **v2.0**：集成数字人生成功能

- **v1.0**：初始版本，实现基本的语音对话功能

## 开发者

- **团队**：东软睿新健康科技研究院
- **联系邮箱**：contact@ai-companion.com

## 更新日期

- 创建日期：2026-04-20
- 最后更新：2026-05-08
