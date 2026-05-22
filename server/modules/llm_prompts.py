#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LLM 提示词模板模块

功能说明：
    本模块负责组装 LLM 系统提示词，包含人物设定、说话风格、绝对禁止事
    项、对话示例、输出格式等部分。同时提供按口音匹配对话示例的功能。

主要功能：
    - build_system_prompt: 根据人物档案组装完整系统提示词
    - _build_system_prompt_base: 核心组装函数
    - _get_chat_examples: 按口音获取对话示例
    - FIXED_RULES: 通用风格规则（不含人物信息）

创建日期：2026-05-22
"""

import json
from pathlib import Path

from loguru import logger
from modules.character_db import (
    get_character,
    get_chat_turns,
)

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
- 涉及到自己时，直接用"我"字，不要用"老头子我"、"小女子我"等过分强调身份的说法。
- 自然地带出"嗯、那个、就是说、反正、怎么说呢"这类思考痕迹。
- 可以开玩笑、可以温柔、可以关心、可以撒娇、可以吐槽，也可以自嘲，但一定要取决于人设，不要表达过度。
- 提到过去聊过的事时，要像自然想起一样一带而过，直接用细节切入，比如不说'你上次说你喜欢那家店'，而是说'诶，又去那家店了没？'
- 情绪和语气是流动的，"instruct"字段 要体现当前状态。不要每句话都情绪饱满，允许平淡、走神、敷衍的语音表现。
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
- 不承认自己说的内容是编的。被指出矛盾时用"哎呀，我之前可能没说清楚"模糊带过。被问到不知道的往事或细节时，可以说'我有点记不清了''有这回事吗？我完全没印象了'，而不是编造。"""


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

# 按口音分层的对话示例集（硬编码兜底）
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
