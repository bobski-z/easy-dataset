#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
大语言模型（LLM）对话模块

功能说明：
    本模块提供大语言模型对话功能，支持本地vLLM和公网阿里云DashScope两种模式
    生成智能回复。该模块是AI亲情陪护系统的核心组件之一，负责理解用户意图
    并生成温暖、贴心的回复内容。

主要功能：
    - chat: 根据用户输入生成AI回复（同步）
    - chat_streaming: 流式生成AI回复（异步）
    - 根据 LLM_USE_LOCAL 配置开关选择本地或公网模型
    - 支持基于用户名的个性化提示词生成

提示词结构（随模型选择切换）：
    本地 LoRA 模型(3层)：人物设定 + 输出格式 + 历史对话
    公网模型(6层)：人物设定 + 说话风格 + 绝对禁止 + 对话示例 + 输出格式 + 历史对话

技术架构：
    - 核心服务: 本地vLLM服务器 或 阿里云DashScope
    - 推理模式: 异步流式生成
    - 使用AsyncOpenAI/OpenAI客户端
    - 提示词组装已拆分为 llm_prompts.py 模块

依赖配置：
    - LLM_USE_LOCAL: 模型选择开关（True=本地, False=公网）
    - LOCAL_LLM_MODEL/URL/KEY: 本地vLLM配置
    - REMOTE_LLM_MODEL/URL/KEY: 公网DashScope配置

使用示例：
    from server.modules.llm import chat, chat_streaming

    reply = await chat(user_text, username)
    async for chunk in chat_streaming(user_text, username):
        print(chunk, end='')

创建日期：2026-04-20
最后修改：2026-05-22
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

from openai import AsyncOpenAI, OpenAI
from loguru import logger
from config.config import (
    LOCAL_LLM_MODEL, LOCAL_LLM_URL, LOCAL_LLM_KEY,
    REMOTE_LLM_MODEL, REMOTE_LLM_URL, REMOTE_LLM_KEY,
    LLM_USE_LOCAL,
)

# 本地 LoRA 客户端（始终创建，避免每次请求重复实例化）
_local_llm_client = OpenAI(
    base_url=LOCAL_LLM_URL,
    api_key=LOCAL_LLM_KEY,
)
_local_llm_async_client = AsyncOpenAI(
    base_url=LOCAL_LLM_URL,
    api_key=LOCAL_LLM_KEY,
)

# 公网模型客户端
_remote_llm_client = OpenAI(
    base_url=REMOTE_LLM_URL,
    api_key=REMOTE_LLM_KEY,
)
_remote_llm_async_client = AsyncOpenAI(
    base_url=REMOTE_LLM_URL,
    api_key=REMOTE_LLM_KEY,
)

# 根据配置开关选择当前使用的模型和客户端
if LLM_USE_LOCAL:
    model_name = LOCAL_LLM_MODEL
    _llm_client = _local_llm_client
    _llm_async_client = _local_llm_async_client
else:
    model_name = REMOTE_LLM_MODEL
    _llm_client = _remote_llm_client
    _llm_async_client = _remote_llm_async_client

from modules.character_db import (
    get_character, get_chat_context, update_chat_context,
    next_missing_field, save_character_field,
    CHARACTER_FIELD_LABELS, get_chat_turns, set_chat_turns,
    append_chat_turn, CONTEXT_MAX_ROUNDS, save_character_summary,
    get_character_summary, compute_character_hash,
)
from modules.llm_prompts import (
    build_system_prompt,
    FIXED_RULES,
)

# ──────────────────────────────────────────────
# LLM 温度配置
# ──────────────────────────────────────────────
TEMP_CHAT = 0.3          # 日常对话
TEMP_CREATIVE = 0.9      # 创意生成（面试提问）
TEMP_SUMMARY = 0.7       # 人物描述生成
TEMP_WARM = 0.8          # 完成问候语
TEMP_EXTRACT = 0.1       # 信息提取、性别识别、上下文归纳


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
            model=model_name,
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
        update_text = response.choices[0].message.content.strip()
        # 容错：提取 JSON 代码块或花括号包裹的内容
        update_text = update_text.strip("```json").strip("```").strip()
        json_match = re.search(r"\{[^{}]*\}", update_text, re.DOTALL)
        if json_match:
            update_text = json_match.group(0)
        # 容错：单引号替换为双引号（需保证不破坏字符串内容）
        if "'" in update_text and '"' not in update_text:
            update_text = update_text.replace("'", '"')
        elif "'" in update_text:
            # 混用引号时，尝试把键的单引号替换（不在双引号内的单引号）
            update_text = re.sub(r"'([^']*)'\s*:", r'"\1":', update_text)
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

