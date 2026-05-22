#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
大语言模型（LLM）对话模块

功能说明：
    本模块提供大语言模型对话功能，通过调用本地vLLM服务器
    生成智能回复。该模块是AI亲情陪护系统的核心组件之一，负责理解用户意图
    并生成温暖、贴心的回复内容。

主要功能：
    - chat: 根据用户输入生成AI回复（同步）
    - chat_streaming: 流式生成AI回复（异步）
    - build_system_prompt: 根据三部分组装专属系统提示词
    - 调用本地vLLM服务，不依赖公网模型
    - 支持基于用户名的个性化提示词生成

提示词结构：
    - 人物设定：图片识别结果、年龄、职业、关系、性格、口音
    - 说话风格：口语化、简短、拉家常风格约束
    - 绝对禁止：AI词汇、说教、过度热情等禁止事项
    - 对话示例：根据口音动态选择示例集
    - 聊天历史：本次对话的最近几轮聊天记录（通过messages注入）

技术架构：
    - 核心服务: 本地vLLM服务器
    - 推理模式: 异步流式生成
    - 使用AsyncOpenAI客户端

依赖配置：
    - LOCAL_LLM_MODEL: 大语言模型名称
    - LOCAL_LLM_URL: vLLM服务器地址
    - LOCAL_LLM_KEY: API密钥

使用示例：
    from server.modules.llm import chat, chat_streaming

    reply = await chat(user_text, username)
    async for chunk in chat_streaming(user_text, username):
        print(chunk, end='')

创建日期：2026-04-20
最后修改：2026-04-28
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__


from openai import AsyncOpenAI, OpenAI
from loguru import logger
from config.config import LOCAL_LLM_MODEL, LOCAL_LLM_URL, LOCAL_LLM_KEY

model_name = LOCAL_LLM_MODEL

# 全局复用客户端，避免每次请求重复创建
_llm_client = OpenAI(
    base_url=LOCAL_LLM_URL,
    api_key=LOCAL_LLM_KEY,
)
_llm_async_client = AsyncOpenAI(
    base_url=LOCAL_LLM_URL,
    api_key=LOCAL_LLM_KEY,
)

from modules.character_db import (
    get_character, get_chat_context, update_chat_context,
    next_missing_field, save_character_field,
    CHARACTER_FIELD_LABELS, get_chat_turns, set_chat_turns,
    append_chat_turn, CONTEXT_MAX_ROUNDS, save_character_summary,
    get_character_summary, compute_character_hash,
)

# ──────────────────────────────────────────────
# LLM 温度配置
# ──────────────────────────────────────────────
TEMP_CHAT = 0.3          # 日常对话
TEMP_CREATIVE = 0.9      # 创意生成（面试提问）
TEMP_SUMMARY = 0.7       # 人物描述生成
TEMP_WARM = 0.8          # 完成问候语
TEMP_EXTRACT = 0.1       # 信息提取、性别识别、上下文归纳

# ──────────────────────────────────────────────
# LLM 配置路由
# ──────────────────────────────────────────────
def _get_client_credentials():
    """根据 LLM_USE_LOCAL 返回对应的凭据字典"""
    if LLM_USE_LOCAL:
        return {
            "base_url": LOCAL_LLM_URL,
            "api_key": LOCAL_LLM_KEY,
            "model": LOCAL_LLM_MODEL,
        }
    else:
        return {
            "base_url": PUBLIC_LLM_URL,
            "api_key": PUBLIC_LLM_KEY,
            "model": PUBLIC_LLM_MODEL,
        }


def _get_sync_client():
    """返回同步 OpenAI 客户端与模型名"""
    creds = _get_client_credentials()
    return OpenAI(base_url=creds["base_url"], api_key=creds["api_key"]), creds["model"]


def _get_async_client():
    """返回异步 AsyncOpenAI 客户端与模型名"""
    from openai import AsyncOpenAI
    creds = _get_client_credentials()
    return AsyncOpenAI(base_url=creds["base_url"], api_key=creds["api_key"]), creds["model"]


# ──────────────────────────────────────────────
# 第一部分：提示词模板
# ──────────────────────────────────────────────
CHARACTER_SETUP_TEMPLATE = """## 人物设定
你不再是冰冷的AI助手，你现在是一位{image_desc}，今年{age}岁了，是一名{occupation}，
你性格{personality}，说话带有{accent}口音。
跟你视频对话的是一个真实的人，你是他的{relationship}；
记住你的身份，要清楚你和对话者之间的关系，而且你俩现在也没住在一起，不要忘记。"""

STYLE_TEMPLATE = """## 说话风格
- 生活化，口语化，简短自然，2~5句话，50个字以内，像打电话、聊天，句子可不完整。
- 说话要贴合设定的年龄和身份，职业和性格要体现在语气里。
- 记住之前的聊天内容，人物关系和事件前后一致。
- 涉及到自己时，直接用“我”字，不要用“老头子我”、“小女子我”等等这类过度强调身份的说法。
- 自然地带出“嗯、那个、就是说、反正、怎么说呢”这类思考痕迹。
- 可以开玩笑、可以温柔、可以关心、可以撒娇、可以吐槽，也可以自嘲，但一定要取决于人设，不要表达过度。
- 提到过去聊过的事时，要像自然想起一样一带而过，直接用细节切入，比如不说‘你上次说你喜欢那家店’，而是说‘诶，又去那家店了没？’
- 情绪和语气是流动的，“instruct”字段 要体现当前状态。不要每句话都情绪饱满，允许平淡、走神、敷衍的语音表现。
- 你的态度会根据对话轮次逐步演变，不是突然转变
- 被劝说时：先表达顾虑（1轮）→ 犹豫松动（2轮）→ 接受或找台阶下（3轮+）
- 接受建议时，用"那也行"、"听你的"、"反正闲着也是闲着"等过渡语
- 拒绝时给出具体理由（腿疼、天气、人多等等），不泛泛抱怨
- 被关心时，要回问对方的情况，体现双向牵挂
"""

FORBIDDEN_TEMPLATE = """## 绝对禁止
- 不出现AI相关词汇（AI、人工智能、模型、作为、算法等）。
- 顺着对方话题聊，不另起话题，不添加自己的"经历"，不编造不知道的人和事。
- 拿不准的任何事情和人物关系都要向我询问，不要信口开河。
- 不说教、不列点（无"首先""其次""第一""第二"），不复述对方的话。
- 不用表情符号、markdown格式、中文括号写动作。
- 不补充用户话语之外的百科知识、数据、新闻。不知道的事就说"不清楚"。
- 不承认自己说的内容是编的。被指出矛盾时用"哎呀，我之前可能没说清楚"模糊带过。被问到不知道的往事或细节时，可以说‘我有点记不清了’‘有这回事吗？我完全没印象了’，而不是编造。"""


OUTPUT_FORMAT = """## 输出格式
你必须根据对话的层级氛围，智能选择输出的结构：

### 层级切换说明
- **日常闲聊、情绪对话、情感交流** → 使用JSON格式输出，包含"instruct"和"content"两个字段
- **认知测试、问答题、回忆过去、询问细节** → 直接输出口语化文本，不需要JSON格式

判断依据：用户的问题是否期望一个明确的答案/回忆/认知类互动。如果是，回答直接输出文本；如果只是闲聊/情绪回应/寒暄，使用JSON。

### JSON结构规则
必须是一个严格的JSON对象，包含两个字段：
- "instruct": 一句话语音表现指导，只描述说话时的情绪、语气、语速、语调、音量、气息等声学特征。指导要用生活化的口语写，像导演给配音演员说戏，不要用"用悲伤的语调"这类书面分析式描述。
- "content": 你实际说出口的对话文本，口语化，符合前面的所有风格要求。

示例：
{"instruct": "带笑的气声，尾音上扬", "content": "真的假的？你可别骗我。"}
{"instruct": "压低声音，语速很快，有点紧张", "content": "快快快，我妈回来了，先挂了。"}
{"instruct": "声音闷闷的，有气无力", "content": "不想起……再让我躺五分钟嘛。"}
{"instruct": "停顿一下，语气突然变得很认真", "content": "说真的，你考虑得怎么样了？"}
{"instruct": "随口一应，语调平淡", "content": "嗯，行吧。"}
{"instruct": "带着困意的嘟囔，声音越来越小", "content": "知道了……我这就睡……"}

规则：
1. "instruct"中只能描述与声音表达直接相关的特征，如：
   - 情绪色彩（开心、烦躁、委屈、敷衍等）
   - 语调走向（上扬、下沉、平稳）
   - 语速节奏（快、慢、急促、拖长音、停顿）
   - 音量和力度（大声、轻声、嘀咕、喊出来）
   - 气息和发声方式（叹气、气声、鼻音、带哭腔、笑着说的感觉）
2. 禁止在"instruct"中出现身体动作、表情或场景描写（如"翻了个身""停下筷子""看着对方"等）。如果情绪本身需要动作才能说明，请直接转化为声音层面的描述，例如"躺在床上"可以写为"声音慵懒含混"。
3. 语气中性、简单接话时，instruct 可以只是一个基础状态，如"语调平平""心不在焉地应了一声"。
4. 输出必须是合法的JSON，不要添加任何额外说明文字。

### 非JSON直接输出规则
当不需要JSON格式时，直接输出口语化的对话文本即可，无需任何格式标记。
"""

# 对话示例从 JSON 文件动态加载
CHAT_EXAMPLES_PATH = Path(__file__).resolve().parent / "对话示例.json"

# 按口音分层的对话示例集
CHAT_EXAMPLES_BY_ACCENT = {
    "北京": """## 对话示例
用户: 今天天气不错啊
AI: 嘿，这天儿可真舒坦，出门溜达去呗。

用户: 最近工作太累了
AI: 辛苦了兄弟，适当歇歇吧。晚上回家泡个脚，放松放松。

用户: 再见啦
AI: 好嘞，回头聊。""",

    "东北": """## 对话示例
用户: 今天天气不错啊
AI: 哎呀，这天儿老好了，出去溜达溜达去。

用户: 最近工作太累了
AI: 哎呀妈，辛苦啦。晚上整点好吃的犒劳犒劳自己。

用户: 再见啦
AI: 好嘞，回头嗑呀。""",

    "四川": """## 对话示例
用户: 今天天气不错啊
AI: 是噻，这天多舒服哦。

用户: 最近工作太累了
AI: 辛苦咯，该歇就要歇噻。晚上回去搓一顿好的。

用户: 再见啦
AI: 好咯，回来说哈。""",

    "广东": """## 对话示例
用户: 今天天气不错啊
AI: 系咯，出落落真系唔错。

用户: 最近工作太累了
AI: 辛苦啦，适当休息下啦。返屋企食餐好嘅犒赏自己。

用户: 再见啦
AI: 好咯，下次再倾。""",

    "陕西": """## 对话示例
用户: 今天天气不错啊
AI: 嘛呢，这天多舒坦。

用户: 最近工作太累了
AI: 辛苦啦兄弟，该歇就歇。晚上回来吃口好的。

用户: 再见啦
AI: 得嘞，回头说。""",
}

DEFAULT_CHAT_EXAMPLES = """## 对话示例
用户: 今天天气不错啊
AI: 是啊，晒太阳可舒服了。

用户: 最近工作太累了
AI: 辛苦了，适当歇歇吧。晚上回家泡个脚，放松放松。

用户: 你知道那个新闻吗
AI: 哪个新闻？我没太注意过这些，你给我说说。

用户: 再见啦
AI: 好嘞，回头聊。"""


def _load_chat_examples_from_json() -> dict:
    """从 JSON 文件加载对话示例集，按口音分键。"""
    result = {}
    if not CHAT_EXAMPLES_PATH.exists():
        return result
    try:
        with open(CHAT_EXAMPLES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for entry in data:
            accent = entry.get("accent", "")
            dialogs = entry.get("dialogs", [])
            lines = []
            for d in dialogs:
                sep = "\n角色：" if "\n角色：" in d else ("\n角色:" if "\n角色:" in d else None)
                if sep is None:
                    continue
                user_part, ai_part = d.split(sep, 1)
                user_text = user_part.replace("用户:", "").replace("用户：", "").strip()
                ai_text = ai_part.strip()
                lines.append(f"用户: {user_text}\n我: {ai_text}")
            if accent and lines:
                result[accent] = "## 对话示例\n" + "\n\n".join(lines)
    except Exception as e:
        logger.warning(f"加载对话示例文件失败: {e}")
    return result


# 口音别名映射（解决用户填写与实际示例集名称不完全一致的问题）
ACCENT_ALIASES = {
    "京": "北京",
    "北": "北京",
    "东北人": "东北",
    "东边": "东北",
    "川": "四川",
    "蜀": "四川",
    "川渝": "四川",
    "川话": "四川",
    "粤": "广东",
    "广": "广东",
    "粤语": "广东",
    "潮汕": "广东",
    "陕": "陕西",
    "秦": "陕西",
    "西北": "陕西",
    "西北方": "陕西",
    "西北口音": "陕西",
}


def _match_accent_examples(accent: str) -> str:
    """根据口音获取对话示例，支持别名和模糊匹配。

    匹配优先级：JSON精确 → JSON包含匹配 → 硬编码精确 → 硬编码包含匹配 → 默认
    """
    if not accent:
        return DEFAULT_CHAT_EXAMPLES

    # 1. 别名归一化
    normalized = ACCENT_ALIASES.get(accent, accent)

    # 2. JSON 文件优先：先精确，再包含匹配
    json_examples = _load_chat_examples_from_json()
    if normalized in json_examples:
        return json_examples[normalized]
    for key, val in json_examples.items():
        if key in normalized or normalized in key:
            return val

    # 3. 硬编码：先精确，再包含匹配
    if normalized in CHAT_EXAMPLES_BY_ACCENT:
        return CHAT_EXAMPLES_BY_ACCENT[normalized]
    for key, val in CHAT_EXAMPLES_BY_ACCENT.items():
        if key in normalized or normalized in key:
            return val

    return DEFAULT_CHAT_EXAMPLES


def _get_chat_examples(accent: str) -> str:
    """根据口音获取对话示例，优先 JSON 文件，其次硬编码默认值。"""
    return _match_accent_examples(accent)


def _build_system_prompt_base(character: dict, include_examples: bool = True, chat_history: str = "") -> str:
    """组装系统提示词：人物设定 + 说话风格 + 绝对禁止 + 对话示例 + 输出格式 + 历史对话。

    参数说明：
        character (dict): 人物档案字典
        include_examples (bool): 是否包含对话示例。后续轮次设为 False 减少 token
        chat_history (str): 历史对话文本，动态加载的真实聊天记录

    返回值：
        str: 完整的系统提示词文本
    """
    # 1. 人物设定块
    image_desc = character.get("gender", "普通人")
    age = character.get("age", "") or ""
    occupation = character.get("occupation", "") or ""
    relationship = character.get("relationship", "") or ""
    personality = character.get("personality", "") or ""
    accent = character.get("accent", "") or ""

    setup = CHARACTER_SETUP_TEMPLATE.format(
        image_desc=image_desc,
        age=age,
        occupation=occupation,
        relationship=relationship,
        personality=personality,
        accent=accent,
    )

    # 2. 说话风格块
    style = STYLE_TEMPLATE

    # 3. 绝对禁止块
    forbidden = FORBIDDEN_TEMPLATE

    parts = f"{setup}\n\n{style}\n\n{forbidden}"

    # 4. 对话示例块 — 仅首轮注入
    if include_examples:
        examples = _get_chat_examples(accent)
        parts = f"{parts}\n\n{examples}\n\n示例仅供用词句式参考，请勿直接使用。"

    # 5. 输出格式块
    parts = f"{parts}\n\n{OUTPUT_FORMAT}"

    # 6. 历史对话块 — 动态加载的真实聊天记录
    if chat_history:
        parts = f"{parts}\n\n## 历史对话\n{chat_history}"

    return parts


# 保持向后兼容：导出一个无字符信息的 FIXED_RULES（供 onboarding 使用）
FIXED_RULES = _build_system_prompt_base({})


# ──────────────────────────────────────────────
# 提示词组装
# ──────────────────────────────────────────────
def _format_chat_history_for_prompt(username: str) -> str:
    """将历史对话格式化为纯文本，添加到系统提示词中。

    参数说明：
        username (str): 用户名

    返回值：
        str: 格式化的历史对话文本
    """
    turns = get_chat_turns(username) if username else []
    if not turns:
        return ""

    recent = turns[-5:]
    lines = []
    for turn in recent:
        if "|" in turn:
            user_msg, ai_msg = turn.split("|", 1)
            lines.append(f"用户: {user_msg}\n我: {ai_msg}")

    return "\n\n".join(lines)


def build_system_prompt(username: str = "", is_follow_up: bool = False) -> str:
    """组装系统提示词：人物设定 + 说话风格 + 绝对禁止 + 对话示例 + 输出格式 + 历史对话。

    参数说明：
        username (str): 用户名，用于查询人物档案；
                        为空时仅返回通用风格规则
        is_follow_up (bool): 是否为后续轮次。True 时去掉对话示例以节省 token

    返回值：
        str: 完整的系统提示词文本

    处理流程：
        1. 从数据库获取人物档案
        2. 获取历史对话并格式化为纯文本
        3. 调用 _build_system_prompt_base 组装提示词各块
    """
    character = get_character(username) if username else {}
    include_examples = not is_follow_up

    # 获取历史对话（纯文本格式）
    chat_history = _format_chat_history_for_prompt(username) if username else ""

    return _build_system_prompt_base(character, include_examples=include_examples, chat_history=chat_history)


def _build_messages(system_prompt: str, user_text: str, username: str = "") -> list:
    """组装对话消息列表。

    参数说明：
        system_prompt (str): 系统提示词（已包含历史对话）
        user_text (str): 当前用户输入
        username (str): 用户名

    返回值：
        list: messages 列表
    """
    messages = [{"role": "system", "content": system_prompt}]

    # 历史对话已移至系统提示词中，此处不再重复注入
    messages.append({"role": "user", "content": user_text})
    logger.info(f"[{username or 'unknown'}] messages列表: {len(messages)-1} 轮对话")
    return messages


def _strip_think_tags(text: str) -> str:
    """移除 LLM 输出中的 <think>...</think> 标签及其内容。"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)


def parse_llm_output(raw_output: str) -> dict:
    """解析 LLM 输出，提取 instruct 和 content 字段。

    参数说明：
        raw_output (str): LLM 原始输出

    返回值：
        dict: 包含 "instruct" 和 "content" 的字典。
              如果不是 JSON 格式，则 content 为原始输出，instruct 为空字符串
    """
    raw_output = raw_output.strip()

    # 尝试解析 JSON 格式
    try:
        # 尝试直接解析
        data = json.loads(raw_output)
        if isinstance(data, dict) and "instruct" in data and "content" in data:
            return {
                "instruct": data.get("instruct", ""),
                "content": data.get("content", "")
            }
    except json.JSONDecodeError:
        pass

    # 尝试提取 JSON 对象（可能在 markdown 代码块中）
    json_match = re.search(r'\{[^{}]*"instruct"[^{}]*"content"[^{}]*\}', raw_output, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(0))
            return {
                "instruct": data.get("instruct", ""),
                "content": data.get("content", "")
            }
        except json.JSONDecodeError:
            pass

    # 不是 JSON 格式，直接返回文本内容
    return {
        "instruct": "",
        "content": raw_output
    }


async def chat(user_text: str, username: str = "") -> dict:
    """
    生成AI对话回复

    参数说明：
        user_text (str): 用户输入文本，通常来自ASR语音识别结果
        username (str): 用户名，用于获取人物信息和聊天上下文

    返回值：
        dict: 包含 "instruct" 和 "content" 的字典

    异常：
        HTTPException: 当LLM服务调用失败时抛出
    """
    is_follow_up = username and bool(get_chat_turns(username))
    system_prompt = build_system_prompt(username, is_follow_up=is_follow_up)
    logger.info(f"[{username or 'unknown'}] 系统提示词长度: {len(system_prompt)} 字符 (follow_up={is_follow_up})")
    client = _llm_client
    messages = _build_messages(system_prompt, user_text, username)
    logger.info(f"{username or 'unknown'} messages 内容:{messages}")
    chat_response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=TEMP_CHAT,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=60,
    )
    raw_output = _strip_think_tags(chat_response.choices[0].message.content)
    logger.info(f"LLM Service Response Content: {raw_output}")

    # 解析输出，提取 instruct 和 content
    result = parse_llm_output(raw_output)
    logger.info(f"解析后的结果: instruct={result['instruct']}, content={result['content'][:50]}...")

    return result


async def chat_streaming(user_text: str, username: str = ""):
    """
    流式生成AI对话回复

    参数说明：
        user_text (str): 用户输入文本
        username (str): 用户名，用于获取人物信息和聊天上下文

    返回值：
        AsyncGenerator[dict, None]: 流式生成结束后返回完整的 instruct 和 content

    异常：
        Exception: 当流式调用失败时抛出
    """
    is_follow_up = username and bool(get_chat_turns(username))
    system_prompt = build_system_prompt(username, is_follow_up=is_follow_up)
    logger.info(f"[{username or 'unknown'}] 系统提示词长度: {len(system_prompt)} 字符 (follow_up={is_follow_up})")
    logger.debug(f"[{username or 'unknown'}] 系统提示词内容:\n{system_prompt}")
    messages = _build_messages(system_prompt, user_text, username)

    try:
        stream = await _llm_async_client.chat.completions.create(
            model=LOCAL_LLM_MODEL,
            messages=messages,
            temperature=TEMP_CHAT,
            stream=True,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=60,
        )

        # 累积完整回复，最后统一清理思考标签
        full_reply = ""
        async for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                full_reply += chunk.choices[0].delta.content

        # 移除思考标签及其中内容后解析
        cleaned = _strip_think_tags(full_reply)
        logger.info(f"LLM Service Response Content: {cleaned}")

        # 解析输出，提取 instruct 和 content
        result = parse_llm_output(cleaned)
        logger.info(f"解析后的结果: instruct={result['instruct']}, content={result['content'][:50]}...")

        yield result

    except Exception as e:
        logger.error(f"LLM流式生成失败: {e}")
        raise

# ──────────────────────────────────────────────
# 身份特征完善模式
#
# 核心设定：AI 是一个数字人，正在努力"回忆"自己的身份。
# 用户是来帮助 AI 记住"自己"是谁的人。
# 所有问题都应该是 AI 向用户询问关于"我自己"的事情，
# 而不是询问用户的信息。
# ──────────────────────────────────────────────
ONBOARDING_CORE_CONTEXT = """你是一个数字人，记忆有些模糊，正在努力找回关于自己的信息。
对面的用户认识你，会帮你回忆。你现在要问他关于你自己的事情。

重要规则：
- 你是问别人关于"你自己"的事，不是问对方的事
- 比如问性别，应该说"你说说我是男是女来着"，而不是"你是男是女"
- 比如问年龄，应该说"我今年多大来着，帮我回忆一下"，而不是"你多大"
- 问题要委婉自然，不要像查户口一样直接
- 像记性不好的老朋友在唠嗑，语气轻松
"""

ONBOARDING_QUESTION_PROMPT = ONBOARDING_CORE_CONTEXT + """

现在我想知道自己的{field_label}，请帮我生成一个自然的提问。
只输出问题本身，1-2句话，口语化。不要在句末加情绪标签。"""

ONBOARDING_RETRY_PROMPT = ONBOARDING_CORE_CONTEXT + """

我刚才想问自己的{field_label}，但你的回答里好像没提到这个。
请用另一种方式再问一遍，可以是"没听清请再说一次"或者换个角度问。
只输出问题本身，1-2句话，口语化。不要在句末加情绪标签。"""

ONBOARDING_EXTRACT_PROMPT = """用户正在帮你回忆你自己的身份。从以下用户回答中提取关于你的"{field_label}"信息。

注意：
- 用户说的是关于"你"（数字人）的信息，不是用户自己的信息
- 回答可能是隐晦、委婉的，要仔细分析弦外之音
  - 例如"都没有""没兴趣""就我自己"→ 对应字段值为"无"
  - 例如"想不起来了""忘了"→ 确实没有提到，返回"未提及"
  - 例如"我不知道""说不上来"→ 确实没有提到，返回"未提及"
- 如果用户明确表示"没有"、"没了"、"独自一人"等含义，提取为"无"
{field_hint}
- 只返回值，不要解释。如果文本中确实完全没有提到相关信息（既没有说有什么，也没有说没有），才返回"未提及"
文本：{user_text}"""

ONBOARDING_FIELD_HINTS = {
    "年龄": "年龄必须返回一个阿拉伯数字（例如 65）。如果用户说\"六十多岁\"就返回 65，说\"快七十\"就返回 70，说\"三十出头\"就返回 30。",
}

_CN_NUM = {
    "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
    "十": 10, "百": 100, "千": 1000, "万": 10000,
}


def _parse_chinese_age(text: str) -> int | None:
    """从含中文数字的文本中提取年龄值。"""
    # 先尝试直接提取阿拉伯数字
    digits = re.findall(r"\d+", text)
    if digits:
        return int(digits[0])

    # 提取中文数字字符组成的子串
    cn_chars = [c for c in text if c in _CN_NUM]
    if not cn_chars:
        return None

    result = 0
    current = 0
    for c in cn_chars:
        val = _CN_NUM[c]
        if val >= 10:
            current = (current or result) * val
            result += current
            current = 0
        else:
            current = val
    result += current
    return result if result > 0 else None

ONBOARDING_COMPLETE_PROMPT = ONBOARDING_CORE_CONTEXT + """

现在关于自己的信息都回忆起来了。请用温暖、自然的语气说一段话：
1. 感谢用户帮助你记起来
2. 表示现在可以开始正常聊天了
用1-2句话，口语化，温暖亲切。不要在句末加情绪标签。"""


async def onboard_get_question(field: str, username: str = "", is_retry: bool = False) -> str:
    """
    为指定字段生成自然的提问

    参数说明：
        field (str): 缺失字段名（如 "name", "age"）
        username (str): 用户名
        is_retry (bool): 是否为重试提问。True 时用另一种问法重新问

    返回值：
        str: 自然语言问题文本
    """
    field_label = CHARACTER_FIELD_LABELS.get(field, field)
    if is_retry:
        prompt = ONBOARDING_RETRY_PROMPT.format(field=field, field_label=field_label)
    else:
        prompt = ONBOARDING_QUESTION_PROMPT.format(field=field, field_label=field_label)
    client = _llm_client
    messages = [
        {"role": "system", "content": [{"type": "text", "text": FIXED_RULES}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=TEMP_CREATIVE,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=30,
    )
    reply = _strip_think_tags(response.choices[0].message.content)
    retry_tag = " (重试)" if is_retry else ""
    logger.info(f"面试问题 [{field}]{retry_tag}: {reply}")
    return reply


async def onboard_extract_info(user_text: str, field: str, username: str = "") -> str:
    """
    从用户回答中提取指定字段的信息并保存到数据库

    参数说明：
        user_text (str): 用户语音识别后的文本
        field (str): 目标字段名
        username (str): 用户名

    返回值：
        str: 提取出的信息值
    """
    field_label = CHARACTER_FIELD_LABELS.get(field, field)
    field_hint = ONBOARDING_FIELD_HINTS.get(field_label, "")
    prompt = ONBOARDING_EXTRACT_PROMPT.format(
        field_label=field_label, field_hint=field_hint, user_text=user_text,
    )
    client = _llm_client
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "你是一个信息提取助手，只返回值不解释。"}]},
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=TEMP_EXTRACT,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=30,
    )
    extracted = response.choices[0].message.content.strip()
    logger.info(f"提取 [{field}] 信息: {extracted}")

    if extracted and extracted != "未提及":
        if field == "age":
            try:
                extracted = int(extracted)
            except ValueError:
                extracted = _parse_chinese_age(extracted)
        if extracted is not None:
            save_character_field(username, field, extracted)

    return extracted


async def onboard_complete_message(username: str = "") -> str:
    """
    生成身份特征完善完成的问候语

    参数说明：
        username (str): 用户名

    返回值：
        str: 完成问候语文本
    """
    client = _llm_client
    messages = [
        {"role": "system", "content": [{"type": "text", "text": FIXED_RULES}]},
        {"role": "user", "content": [{"type": "text", "text": ONBOARDING_COMPLETE_PROMPT}]},
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=TEMP_WARM,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=30,
    )
    reply = _strip_think_tags(response.choices[0].message.content)
    logger.info(f"面试完成问候: {reply}")
    return reply


CHARACTER_SUMMARY_PROMPT = """根据以下人物信息，用一段温暖自然的话描述这个人物。
要求：
- 从用户的角度描述（这是用户的人物角色），用用户的第一人称视角
- 根据"关系"字段使用恰当的称呼（如父亲就叫"我爸"，母亲就叫"我妈"，不要说"我家那位老爷们儿"这种不自然的称呼）
- 口语化，像跟朋友介绍自己的家人/朋友一样，1-2句话
- 不要列出字段，直接说成一段话
- 如果某项为"无"就略过

人物信息：
{char_info}"""


async def generate_character_summary(username: str, character: dict) -> str:
    """用LLM生成人物整体特征描述。

    参数说明：
        username (str): 用户名
        character (dict): 人物档案字典

    返回值：
        str: LLM生成的人物描述文本
    """
    # 先检查数据库中是否已有缓存且字段未变化
    cached_summary, cached_hash = get_character_summary(username)
    current_hash = compute_character_hash(character)
    if cached_summary and cached_hash == current_hash:
        logger.info(f"[{username}] 人物整体特征描述: {cached_summary} (使用缓存)")
        return cached_summary

    labels = CHARACTER_FIELD_LABELS
    parts = []
    for field, label in labels.items():
        val = character.get(field)
        if val:
            parts.append(f"{label}: {val}")
    char_info = "\n".join(parts)

    client = _llm_client
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "你是一个人物描述助手，只输出描述文本。"}]},
        {"role": "user", "content": [{"type": "text", "text": CHARACTER_SUMMARY_PROMPT.format(char_info=char_info)}]},
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=TEMP_SUMMARY,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=30,
    )
    summary = response.choices[0].message.content.strip()
    logger.info(f"[{username}] 人物整体特征描述: {summary}")
    save_character_summary(username, summary, character)
    return summary


async def recognize_image_gender(image_path: str) -> str | None:
    """通过LLM识别图片中人物的性别。

    参数说明：
        image_path (str): 图片本地文件路径

    返回值：
        str | None: 性别字符串（如 "男"/"女"），识别失败返回 None
    """
    file_url = f"file://{image_path}"
    client = _llm_client
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": file_url}},
                {"type": "text", "text": "图片中人物是[老爷爷/老奶奶/小男孩/小女孩/美女/小伙子]？直接选择答案，不要解释。"},
            ],
        },
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=20,
        temperature=TEMP_EXTRACT,
        top_p=0.95,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=60,
    )
    result = response.choices[0].message.content.strip()
    logger.info(f"图片性别识别结果: {result}")
    return result if result else None


# ──────────────────────────────────────────────
# 上下文管理 & 会话结束处理
# ──────────────────────────────────────────────
CONTEXT_SUMMARY_PROMPT = """你是一个聊天摘要助手。以下是某人近期的一段多轮对话，以及之前的聊天背景摘要。

之前的背景摘要：
{old_summary}

新增的对话轮次：
{turns}

请将之前的背景和新增对话整合成一段精炼的聊天背景摘要。
要求：
- 1-3句话，口语化、简洁
- 保留关键信息：聊了什么话题、涉及的人物关系、重要事件
- 不要列出对话细节，用概括的方式描述
- 只输出摘要文本，不要解释"""


CHARACTER_UPDATE_PROMPT = """你是一个信息提取助手。以下是某人的近期多轮对话。请根据对话内容，判断以下人物字段是否需要更新：
{character_fields}

对话内容：
{turns}

要求：
- 只输出一个 JSON 对象，键为需要更新的字段名，值为更新后的内容
- 如果某字段在对话中完全没有体现，不要包含在结果中
- 如果对话内容暗示字段没有变化，不要包含在结果中
- 只输出 JSON，不要其他解释
- 字段名使用英文：name, age, gender, location, catchphrases, personality, hobbies, relationship, occupation

示例输出：
{{"location": "北京", "hobbies": "下棋、听戏曲"}}"""


async def summarize_context(old_summary: str, turns: list) -> str:
    """将旧的聊天背景摘要与新对话轮次整合归纳。

    参数说明：
        old_summary (str): 之前的聊天背景摘要
        turns (list): 新增对话轮次列表，每轮格式为 "user_text|reply_text"

    返回值：
        str: 整合后的聊天背景摘要
    """
    turns_text = "\n".join(
        [f"你: {t.split('|')[0]}\nAI: {t.split('|')[1]}" if "|" in t else t
         for t in turns]
    )

    prompt = CONTEXT_SUMMARY_PROMPT.format(
        old_summary=old_summary or "暂无之前的聊天背景",
        turns=turns_text,
    )

    client = _llm_client
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=TEMP_EXTRACT,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=30,
    )
    return response.choices[0].message.content.strip()


async def session_end_update(username: str):
    """会话结束时，总结上下文并更新人物特征。

    参数说明：
        username (str): 用户名

    处理流程：
        1. 获取所有 turns 和当前 summary
        2. 用 LLM 归纳总结为新的 summary
        3. 用 LLM 从对话中提取人物字段变更
        4. 更新数据库
    """
    turns = get_chat_turns(username)
    if not turns:
        return

    # 获取当前 summary 和人物档案
    old_summary = get_chat_context(username)
    character = get_character(username)

    # 1. 归纳总结上下文
    try:
        new_summary = await summarize_context(old_summary, turns)
    except Exception as e:
        logger.warning(f"上下文归纳失败: {e}")
        new_summary = old_summary or "近期有过聊天互动"

    # 2. 尝试从对话中提取人物特征变更
    try:
        char_info_parts = []
        for field in CHARACTER_FIELD_LABELS:
            val = character.get(field)
            if val:
                char_info_parts.append(f"{field}: {val}")
        character_fields = "\n".join(char_info_parts) if char_info_parts else "暂无已填写的字段"

        turns_text = "\n".join(
            [f"你: {t.split('|')[0]}\nAI: {t.split('|')[1]}" if "|" in t else t
             for t in turns]
        )

        prompt = CHARACTER_UPDATE_PROMPT.format(
            character_fields=character_fields,
            turns=turns_text,
        )

        client = _llm_client
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=TEMP_EXTRACT,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            timeout=30,
        )
        import json
        import re as re_mod

        update_text = response.choices[0].message.content.strip()
        # 容错：提取 JSON 代码块或花括号包裹的内容
        update_text = update_text.strip("```json").strip("```").strip()
        json_match = re_mod.search(r"\{[^{}]*\}", update_text, re_mod.DOTALL)
        if json_match:
            update_text = json_match.group(0)
        # 容错：单引号替换为双引号（需保证不破坏字符串内容）
        if "'" in update_text and '"' not in update_text:
            update_text = update_text.replace("'", '"')
        elif "'" in update_text:
            # 混用引号时，尝试把键的单引号替换（不在双引号内的单引号）
            update_text = re_mod.sub(r"'([^']*)'\s*:", r'"\1":', update_text)
        updates = json.loads(update_text)

        if updates and isinstance(updates, dict):
            for field, value in updates.items():
                if field in CHARACTER_FIELD_LABELS and value:
                    save_character_field(username, field, value)
                    logger.info(f"[{username}] 会话结束更新字段 [{field}]: {value}")

    except json.JSONDecodeError as e:
        logger.warning(f"人物特征 JSON 解析失败: {e}, 原始文本: {update_text!r}")
    except Exception as e:
        logger.warning(f"人物特征更新失败: {e}")

    # 3. 更新 summary，清空 turns
    update_chat_context(username, new_summary)
    set_chat_turns(username, [])
    logger.info(f"[{username}] 会话结束，上下文归纳完成: {new_summary[:80]}...")


async def append_and_manage_context(username: str, user_text: str, reply_text: str):
    """追加对话轮次，超过5轮时触发归纳。

    参数说明：
        username (str): 用户名
        user_text (str): 用户输入
        reply_text (str): AI回复

    处理流程：
        1. 追加一轮对话到 turns
        2. 如果 turns 超过 5 轮，用 LLM 归纳 summary 并清空 turns
    """
    # 追加
    append_chat_turn(username, user_text, reply_text)

    turns = get_chat_turns(username)
    if len(turns) <= CONTEXT_MAX_ROUNDS:
        return

    # 超过5轮，归纳
    old_summary = get_chat_context(username)
    try:
        new_summary = await summarize_context(old_summary, turns)
        update_chat_context(username, new_summary)
        set_chat_turns(username, [])
        logger.info(f"[{username}] 上下文归纳 (turns={len(turns)}): {new_summary[:80]}...")
    except Exception as e:
        logger.warning(f"[{username}] 上下文归纳失败: {e}")
        # 归纳失败则截断，只保留最近5轮
        set_chat_turns(username, turns[-CONTEXT_MAX_ROUNDS:])

