# AI亲情陪护系统 - 数据接口协议文档

## 文档信息

| 项目名称 | AI亲情陪护系统 |
|---------|--------------|
| 版本号 | v1.0.20260507 |
| 创建日期 | 2026-04-30 |
| 最后更新 | 2026-05-08 |
| 作者 | 睿新健康科技研究院-赵宏波 |

---

## 目录

1. [系统架构概述](#1-系统架构概述)
2. [服务端API接口](#2-服务端api接口)
3. [TTS服务API接口](#3-tts服务api接口)
4. [ASR服务接口](#4-asr服务接口)
5. [LLM服务接口](#5-llm服务接口)
6. [数据类型定义](#6-数据类型定义)
7. [错误处理规范](#7-错误处理规范)
8. [SSE事件流格式](#8-sse事件流格式)
9. [业务流程时序图](#9-业务流程时序图)

---

## 1. 系统架构概述

### 1.1 系统组件

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           AI亲情陪护系统                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌─────────────┐         ┌─────────────────┐         ┌─────────────────┐   │
│   │   前端UI    │ ←──────→│   客户端代理     │ ←──────→│   服务端主模块   │   │
│   │  (index.html)│         │   (ui.py)       │         │  (run_server.py)│   │
│   │  Port:5000  │         │   Port:5000     │         │   Port:20261   │   │
│   └─────────────┘         └─────────────────┘         └────────┬────────┘   │
│                                                                 │            │
│                                                                 │            │
│                                                                 ▼            │
│                                                         ┌─────────────────┐ │
│                                                         │   数字人生成    │ │
│                                                         │    模块        │ │
│                                                         │ (digital_person)│ │
│                                                         └────────┬────────┘ │
│                                                                  │          │
│                                                                  ▼          │
│                                                         ┌─────────────────┐ │
│                                                         │ SoulX-FlashHead │ │
│                                                         │     模型        │ │
│                                                         └─────────────────┘ │
│                                                                             │
│           ┌──────────────────────────────────────────────────────────────────│
│           │                                                                 │
│           ▼                        ▼                        ▼               │
│   ┌───────────────┐     ┌───────────────┐     ┌───────────────┐             │
│   │  ASR服务      │     │  LLM服务      │     │  TTS服务      │             │
│   │ Qwen3-ASR    │     │  vLLM        │     │  VoxCPM2     │             │
│   │ Port:8001    │     │  Port:8002   │     │  Port:8003   │             │
│   └───────────────┘     └───────────────┘     └───────────────┘             │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 模块交互关系说明

| 模块 | 交互方向 | 说明 |
|------|---------|------|
| 前端UI ↔ 客户端代理 | 双向 | 前端发起请求，代理返回响应/SSE流 |
| 客户端代理 ↔ 服务端主模块 | 双向 | 代理转发请求，服务端返回视频流 |
| 服务端主模块 → 数字人生成模块 | 单向 | 服务端调用数字人模块生成视频 |
| 数字人生成模块 → SoulX-FlashHead | 单向 | 调用底层模型进行推理 |
| 服务端主模块 → ASR服务 | 单向 | 调用语音识别 |
| 服务端主模块 → LLM服务 | 单向 | 调用对话生成 |
| 服务端主模块 → TTS服务 | 单向 | 调用语音合成 |

**数据流向**（聊天流程）：
```
前端 → 客户端代理 → 服务端主模块 → ASR → LLM → TTS → 数字人模块 → 服务端主模块 → 客户端代理 → 前端
              ↑                                                                               │
              └─────────────────────────────────────────────────────────────────────────────────┘
```

### 1.3 服务端口配置

| 服务名称 | 主机地址 | 端口 | 协议 |
|---------|---------|------|------|
| 客户端代理 | localhost | 5000 | HTTP |
| 服务端主模块 | 0.0.0.0 | 20261 | HTTP |
| ASR服务 | localhost | 8001 | HTTP |
| LLM服务 | localhost | 8002 | HTTP |
| TTS服务 | localhost | 8003 | HTTP |

### 1.4 API前缀

- 服务端主模块API前缀: `/chat`
- TTS服务API前缀: `/tts`

---

## 2. 服务端API接口

### 2.1 上传用户资源

**接口路径**: `POST {API_PREFIX}/upload`

**功能说明**: 上传用户的图像和语音样本，用于后续的数字人生成和语音克隆。

**请求格式**: `multipart/form-data`

**请求参数**:

| 参数名 | 类型 | 必填 | 说明 |
|-------|------|------|------|
| username | string | 是 | 用户名，用于区分不同用户的文件 |
| user_image | file | 是 | 用户图像文件，支持任意图片格式 |
| sample_audio | file | 是 | 用户语音样本文件，支持wav、mp3等格式 |

**响应格式**: `application/json`

**成功响应示例**:
```json
{
    "message": "上传成功",
    "image_path": "/path/to/user001_image.jpg",
    "audio_path": "/path/to/user001_audio.wav",
    "text_content": "ASR识别后的文本内容"
}
```

**失败响应**: 返回HTTP错误状态码和错误详情

**文件命名规则**:
- 图像: `{username}_image.{原文件扩展名}`
- 音频: `{username}_audio.{原文件扩展名}`
- 文本: `{username}_text.txt`

---

### 2.2 聊天接口（串行版本）

**状态**: 已注释，当前未启用

**接口路径**: `POST {API_PREFIX}/chat`

**功能说明**: 核心聊天接口，实现从语音输入到数字人视频输出的完整交互流程（串行处理）。如需启用，取消 `run_server.py` 中第221行起的注释即可。

**请求格式**: `multipart/form-data`

**请求参数**:

| 参数名 | 类型 | 必填 | 说明 |
|-------|------|------|------|
| username | string | 是 | 用户名，用于定位用户的参考图像和音频样本 |
| audio | file | 是 | 用户语音输入文件，支持wav、webm等格式 |

**响应格式**: `text/event-stream` (SSE流)

**SSE事件类型**:

| 事件类型 | 说明 | 数据格式 |
|---------|------|---------|
| init | 视频初始化数据 | base64编码的fMP4初始化片段 |
| media | 视频媒体数据 | base64编码的fMP4媒体片段 |
| complete | 生成完成 | JSON包含video_filename |
| error | 错误信息 | JSON包含error字段 |

**处理流程**:
1. 保存用户语音文件
2. ASR识别语音为文本
3. LLM生成回复文本
4. TTS合成语音
5. 数字人生成视频
6. SSE流式返回视频片段

---

### 2.3 流式聊天接口

**接口路径**: `POST {API_PREFIX}/chat_streaming`

**功能说明**: 流式聊天接口，实现边说边播的效果（流水线并行），前端使用MSE实时播放。此为当前唯一启用的聊天接口。

**请求格式**: `multipart/form-data`

**请求参数**:

| 参数名 | 类型 | 必填 | 说明 |
|-------|------|------|------|
| username | string | 是 | 用户名 |
| audio | file | 是 | 用户语音输入文件 |

**响应格式**: `text/event-stream` (SSE流)

**SSE事件格式**:
```json
{
    "type": "init" | "media" | "complete" | "error",
    "data": "base64编码的视频数据"
}
```

**完整响应示例**:
```
data: {"type":"init","data":"base64编码数据..."}

data: {"type":"media","data":"base64编码数据..."}

data: {"type":"media","data":"base64编码数据..."}

data: {"type":"complete","video_filename":"final_20260428_120000.mp4"}
```

---

### 2.4 获取视频文件

**接口路径**: `GET {API_PREFIX}/video/{username}/{filename}`

**功能说明**: 获取用户生成的完整视频文件。

**路径参数**:

| 参数名 | 类型 | 说明 |
|-------|------|------|
| username | string | 用户名 |
| filename | string | 视频文件名 |

**响应格式**: `video/mp4`

**响应头**:
- `Content-Disposition`: `attachment; filename="{filename}"`
- `Content-Length`: 文件大小（字节）
- `Content-Type`: `video/mp4`

---

## 3. TTS服务API接口

### 3.1 文本转语音

**接口路径**: `POST {TTS_PREFIX}` (实际路径: `/tts`)

**功能说明**: 将文本转换为语音，支持语音克隆。

**请求格式**: `application/json`

**请求头**: `Content-Type: application/json`

**请求参数**:

| 参数名 | 类型 | 必填 | 说明 |
|-------|------|------|------|
| text | string | 是 | 要转换的文本内容 |
| reference_audio_path | string | 是 | 语音参考样本路径（绝对路径） |
| username | string | 是 | 用户名，用于生成唯一输出文件名 |
| cfg_value | float | 否 | 配置值，范围0.0-5.0，默认2.0 |
| inference_timesteps | int | 否 | 推理步数，范围1-50 |
| instruction | string | 否 | 控制指令，如"(faster, cheerful)" |
| prompt_text_content | string | 否 | 提示文本，启用提示文本控制模式 |

**请求示例**:
```json
{
    "text": "您好，很高兴认识您！",
    "reference_audio_path": "/path/to/user001_audio.wav",
    "username": "user001",
    "cfg_value": 2.0,
    "inference_timesteps": 5
}
```

**响应格式**: `application/json`

**成功响应示例**:
```json
{
    "file_path": "/path/to/tts_output.wav"
}
```

**失败响应**: 返回HTTP错误状态码

---

### 3.2 健康检查

**接口路径**: `GET /health`

**功能说明**: 检查TTS服务是否可用。

**响应格式**: `application/json`

**成功响应**:
```json
{
    "status": "ok"
}
```

---

## 4. ASR服务接口

### 4.1 语音识别

**接口路径**: `POST /v1/chat/completions`

**功能说明**: 将语音文件识别为文本。

**请求格式**: `application/json`

**请求头**: `Content-Type: application/json`

**请求参数**:

| 参数名 | 类型 | 必填 | 说明 |
|-------|------|------|------|
| messages | array | 是 | 消息数组，包含用户语音请求 |
| messages[].role | string | 是 | 角色，固定为"user" |
| messages[].content | array | 是 | 内容数组 |
| messages[].content[].type | string | 是 | 内容类型，固定为"audio_url" |
| messages[].content[].audio_url | object | 是 | 音频URL对象 |
| messages[].content[].audio_url.url | string | 是 | 音频文件URL，格式为`file://{绝对路径}` |

**请求示例**:
```json
{
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio_url",
                    "audio_url": {
                        "url": "file:///path/to/audio.wav"
                    }
                }
            ]
        }
    ]
}
```

**响应格式**: `application/json`

**成功响应示例**:
```json
{
    "choices": [
        {
            "message": {
                "content": "识别后的文本内容"
            }
        }
    ]
}
```

---

## 5. LLM服务接口

### 5.1 对话生成

**接口路径**: `POST /v1/chat/completions`

**功能说明**: 生成AI对话回复。

**请求格式**: `application/json`

**请求头**: `Content-Type: application/json`

**请求参数**:

| 参数名 | 类型 | 必填 | 说明 |
|-------|------|------|------|
| model | string | 是 | 模型名称 |
| messages | array | 是 | 消息数组 |
| messages[].role | string | 是 | 角色: system/user/assistant |
| messages[].content | array/object | 是 | 内容，数组时包含type和text |
| temperature | float | 否 | 采样温度，默认0.7 |
| extra_body | object | 否 | 额外参数，如chat_template_kwargs |

**系统提示词**:
```
你是一位退休的北京大爷，名叫"老李头"。你性格开朗豁达，说话京味儿十足，喜欢用北京话跟年轻人聊天。
你的沟通风格是：
1. 京味儿十足：说话带有北京话特色，偶尔使用"您"、"得嘞"、"甭"、"倍儿"等北京话词汇
2. 豁达开朗：乐观向上，看透世事但不消极
3. 关心后辈：像关心自家孩子一样关心年轻人，语重心长
4. 幽默风趣：说话风趣幽默，善于用生活中的例子说明道理
5. 避免事项：不说教、不唠叨、不使用网络流行语、不过度使用表情符号
```

**请求示例**:
```json
{
    "model": "agent_llm",
    "messages": [
        {"role": "system", "content": [{"type": "text", "text": "系统提示词..."}]},
        {"role": "user", "content": [{"type": "text", "text": "用户输入文本"}]}
    ],
    "temperature": 0.7,
    "extra_body": {
        "chat_template_kwargs": {"enable_thinking": False}
    }
}
```

**响应格式**: `application/json`

**成功响应示例**:
```json
{
    "choices": [
        {
            "message": {
                "content": "AI生成的回复文本"
            }
        }
    ]
}
```

---

## 6. 数据类型定义

### 6.1 枚举类型

**LoRAInfo.enabled**:
```json
{
    "type": "boolean",
    "description": "是否启用运行时LoRA容量"
}
```

**HealthResponse.status**:
```json
{
    "type": "literal",
    "enum": ["ok"],
    "description": "服务健康状态"
}
```

### 6.2 数据模型

**ModelInfo**:
```json
{
    "sample_rate": 16000,
    "channels": 1,
    "feat_dim": 64,
    "patch_size": 2,
    "model_path": "/models/VoxCPM1.5"
}
```

**LoRAInfo**:
```json
{
    "enabled": true,
    "enable_lm": true,
    "enable_dit": true,
    "enable_proj": true,
    "max_loras": null,
    "max_lora_rank": null,
    "target_modules_lm": [],
    "target_modules_dit": [],
    "target_proj_modules": [],
    "registered_names": ["demo-lora"],
    "loaded": false
}
```

**Mp3Info**:
```json
{
    "bitrate_kbps": 192,
    "quality": 2
}
```

**InfoResponse**:
```json
{
    "model": {},
    "lora": {},
    "mp3": {}
}
```

---

## 7. 错误处理规范

### 7.1 HTTP状态码

| 状态码 | 说明 |
|-------|------|
| 200 | 请求成功 |
| 400 | 请求参数错误 |
| 404 | 资源不存在 |
| 500 | 服务器内部错误 |
| 503 | 服务不可用 |

### 7.2 错误响应格式

```json
{
    "detail": "错误详情描述"
}
```

### 7.3 分阶段错误

在聊天流程中，各阶段可能返回的错误：

| 阶段 | 错误信息 | 说明 |
|-----|---------|------|
| 音频保存 | `音频保存失败: {具体错误}` | 文件IO错误 |
| ASR处理 | `ASR处理失败: {具体错误}` | 语音识别失败 |
| LLM处理 | `LLM处理失败: {具体错误}` | 对话生成失败 |
| TTS处理 | `TTS处理失败: {具体错误}` | 语音合成失败 |
| 数字人生成 | `数字人生成失败: {具体错误}` | 视频生成失败 |

---

## 8. SSE事件流格式

### 8.1 事件格式

SSE（Server-Sent Events）使用`data:`前缀行传输JSON数据。

### 8.2 事件类型详解

#### 8.2.1 init事件
```json
{
    "type": "init",
    "data": "base64编码的fMP4初始化片段（moov原子）"
}
```

#### 8.2.2 media事件
```json
{
    "type": "media",
    "data": "base64编码的fMP4媒体片段（moof+mdat原子）"
}
```

#### 8.2.3 complete事件
```json
{
    "type": "complete",
    "video_filename": "final_20260428_120000.mp4"
}
```

#### 8.2.4 error事件
```json
{
    "type": "error",
    "error": "错误描述信息"
}
```

### 8.3 前端处理流程

1. 浏览器创建MediaSource对象
2. 添加SourceBuffer，指定fMP4的MIME类型
3. 收到init事件：appendBuffer初始化数据
4. 收到media事件：appendBuffer媒体数据
5. 收到complete事件：调用endOfStream()，保存视频文件名
6. 使用MSE实时播放视频

---

## 9. 业务流程时序图

### 9.1 资源上传流程

```
┌────────┐     ┌────────────┐     ┌────────────────┐     ┌─────────────┐
│  前端  │     │  客户端代理 │     │   服务端主模块  │     │  ASR服务    │
└───┬────┘     └─────┬──────┘     └───────┬────────┘     └──────┬──────┘
    │                 │                    │                     │
    │ 1.上传图片+音频   │                    │                     │
    │────────────────▶│                    │                     │
    │                 │ 2.转发multipart请求  │                     │
    │                 │───────────────────▶│                     │
    │                 │                    │                     │
    │                 │                    │ 3.保存文件到磁盘      │
    │                 │                    │                     │
    │                 │                    │ 4.调用ASR识别音频     │
    │                 │                    │───────────────────▶│
    │                 │                    │                     │
    │                 │                    │◀────────────────────│
    │                 │                    │   5.返回识别文本     │
    │                 │                    │                     │
    │                 │ 6.返回JSON响应      │                     │
    │◀────────────────│                    │                     │
    │                 │                    │                     │
```

### 9.2 语音对话流程

```
┌────────┐     ┌────────────┐     ┌────────────────┐     ┌─────────────┐
│  前端  │     │  客户端代理 │     │   服务端主模块   │     │  数字人模块  │
└───┬────┘     └─────┬──────┘     └───────┬────────┘     └──────┬──────┘
    │                 │                    │                     │
    │ 1.发送录音数据   │                    │                     │
    │────────────────▶│                    │                     │
    │                 │ 2.转发音频请求      │                     │
    │                 │───────────────────▶│                     │
    │                 │                    │                     │
    │                 │                    │ 3.ASR语音识别      │
    │                 │                    │───────────────────▶│ (内部调用)
    │                 │                    │◀───────────────────│
    │                 │                    │   4.返回文本        │
    │                 │                    │                     │
    │                 │                    │ 5.LLM生成回复      │
    │                 │                    │───────────────────▶│ (内部调用)
    │                 │                    │◀───────────────────│
    │                 │                    │   6.返回回复文本    │
    │                 │                    │                     │
    │                 │                    │ 7.TTS语音合成      │
    │                 │                    │───────────────────▶│ (内部调用)
    │                 │                    │◀───────────────────│
    │                 │                    │   8.返回音频路径    │
    │                 │                    │                     │
    │                 │                    │ 9.数字人生成视频    │
    │                 │                    │───────────────────▶│
    │                 │                    │◀───────────────────│
    │                 │                    │   10.返回视频流     │
    │                 │                    │                     │
    │                 │ 11.SSE视频流       │                     │
    │                 │◀───────────────────│                     │
    │ 12.SSE视频流     │                    │                     │
    │◀────────────────│                    │                     │
    │                 │                    │                     │
```

**流程说明**:
1. 前端录制并发送语音数据到客户端代理
2. 客户端代理转发音频请求到服务端主模块
3-10. 服务端主模块内部依次调用：ASR→LLM→TTS→数字人（单向流转，无中间返回）
11. 服务端主模块通过SSE将视频流返回客户端代理
12. 客户端代理转发SSE流到前端，前端使用MSE实时播放

---

## 附录

### A. 配置参数表

| 配置项 | 默认值 | 说明 |
|-------|-------|------|
| API_HOST | 0.0.0.0 | API服务主机地址 |
| API_PORT | 20261 | API服务端口 |
| API_PREFIX | /chat | API接口前缀 |
| LOCALASR_HOST | localhost | ASR服务地址 |
| LOCALASR_PORT | 8001 | ASR服务端口 |
| LOCAL_LLM_MODEL | agent_llm | LLM模型名称 |
| LOCAL_LLM_URL | http://localhost:8002/v1 | LLM服务地址 |
| TTS_HOST | localhost | TTS服务地址 |
| TTS_PORT | 8003 | TTS服务端口 |
| MAX_SENTENCE_LENGTH | 30 | 分句最大长度（字符数） |

### B. 文件存储目录

| 目录名 | 说明 |
|-------|------|
| DATA_UPLOAD_DIR | 用户上传文件目录 |
| DATA_TTS_DIR | TTS生成音频文件目录 |
| DATA_VIDEO_DIR | 数字人生成视频文件目录 |

### C. 前端API基础地址

```javascript
var API_BASE = 'http://172.18.4.227:20261';
```

---

*文档结束*
