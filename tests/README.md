# ASR 测试目录

本目录包含语音识别 (ASR) 功能的测试程序。

## 测试程序

- `test_asr.py`: ASR 语音识别测试脚本

## 使用方法

### 基本用法

```bash
cd tests
python test_asr.py <音频文件路径>
```

### 示例

```bash
# 测试 WAV 文件
python test_asr.py test_audio.wav

# 指定输出文件
python test_asr.py test_audio.wav -o result.txt
```

### 参数说明

| 参数 | 类型 | 说明 |
|------|------|------|
| `audio_file` | 必填 | 要测试的音频文件路径（支持 wav/mp3 格式） |
| `-o, --output` | 可选 | 输出结果文本文件路径，默认为 `asr_result.txt` |

## 配置说明

测试程序使用 `server/config/config.py` 中的公网 ASR 配置：

- `PUBLICASR_HOST`: API 端点地址
- `PUBLICASR_MODEL`: 使用的模型名称（FunAudioLLM/SenseVoiceSmall）
- `PUBLICASR_KEY`: API 密钥

## 依赖要求

确保已安装以下依赖：

```bash
pip install requests loguru
```

## 预期输出

成功时会在控制台显示识别结果，并将文本保存到输出文件。

失败时会输出错误信息，返回码为非 0。
