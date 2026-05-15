#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
人物数据库模块

功能说明：
    本模块提供人物档案和聊天上下文摘要的sqlite3数据库管理功能。
    通过数据库存储每个用户对应的人物设定及聊天历史摘要，
    为LLM模块生成专属提示词提供数据支撑。

主要功能：
    - get_character: 根据用户名获取人物档案信息
    - save_character: 保存或更新人物档案
    - get_chat_context: 获取用户的聊天上下文摘要
    - update_chat_context: 更新用户的聊天上下文摘要
    - is_character_complete: 判断人物特征是否采集完整
    - get_missing_fields: 获取缺失的特征字段列表
    - next_missing_field: 随机返回下一个待采集字段
    - save_character_field: 保存单个特征字段
    - save_user_media: 保存用户图片音频路径
    - get_user_media: 获取用户图片音频路径

技术架构：
    - 存储引擎: sqlite3 (WAL模式)
    - 数据库文件: data/characters.db
    - 数据表: characters (人物档案), chat_context (聊天摘要), user_media (媒体文件路径)

依赖配置：
    - DB_PATH: 数据库文件路径 (server/data/characters.db)

使用示例：
    from server.modules.character_db import (
        save_character, get_character,
        update_chat_context, get_chat_context,
        is_character_complete, get_missing_fields,
        next_missing_field, save_character_field,
    )

    save_character("user1", name="老王", age=55, personality="幽默风趣")
    char = get_character("user1")
    update_chat_context("user1", "用户刚聊了工作压力话题")

创建日期：2026-05-07
最后修改：2026-05-07
"""

import hashlib
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "characters.db"

# 身份特征字段列表（采集顺序）
CHARACTER_FIELDS = [
    "name", "age", "gender", "location", "catchphrases",
    "personality", "hobbies", "relationship", "occupation", "accent",
]

CHARACTER_FIELD_LABELS = {
    "name": "名字",
    "age": "年龄",
    "gender": "性别",
    "location": "所在地",
    "catchphrases": "口头语",
    "personality": "性格特点",
    "hobbies": "兴趣爱好",
    "relationship": "与我的关系",
    "occupation": "职业",
    "accent": "口音",
}


def _get_connection():
    """获取数据库连接，自动创建数据库和表。"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    _init_tables(conn)
    return conn


def _init_tables(conn: sqlite3.Connection):
    """初始化数据库表结构。"""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS characters (
            username TEXT PRIMARY KEY,
            name TEXT,
            age INTEGER,
            gender TEXT,
            location TEXT,
            catchphrases TEXT,
            personality TEXT,
            hobbies TEXT,
            relationship TEXT,
            occupation TEXT
        );

        CREATE TABLE IF NOT EXISTS chat_context (
            username TEXT PRIMARY KEY,
            summary TEXT,
            turns TEXT,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS user_media (
            username TEXT PRIMARY KEY,
            image_path TEXT,
            audio_path TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    """)
    # 增量迁移：为旧表添加缺失列
    try:
        conn.execute("ALTER TABLE chat_context ADD COLUMN turns TEXT")
    except sqlite3.OperationalError:
        pass  # 列已存在
    try:
        conn.execute("ALTER TABLE characters ADD COLUMN relationship TEXT")
    except sqlite3.OperationalError:
        pass  # 列已存在
    try:
        conn.execute("ALTER TABLE characters ADD COLUMN occupation TEXT")
    except sqlite3.OperationalError:
        pass  # 列已存在
    try:
        conn.execute("ALTER TABLE characters ADD COLUMN accent TEXT")
    except sqlite3.OperationalError:
        pass  # 列已存在
    try:
        conn.execute("ALTER TABLE characters ADD COLUMN character_summary TEXT")
    except sqlite3.OperationalError:
        pass  # 列已存在
    try:
        conn.execute("ALTER TABLE characters ADD COLUMN summary_hash TEXT")
    except sqlite3.OperationalError:
        pass  # 列已存在
    conn.commit()


def get_character(username: str) -> dict:
    """
    根据用户名获取人物档案

    参数说明：
        username (str): 用户名

    返回值：
        dict: 人物档案字典，包含 name/age/gender 等字段；
              若用户不存在则返回空字典
    """
    conn = _get_connection()
    cursor = conn.execute("SELECT * FROM characters WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()

    if row is None:
        return {}

    columns = [desc[0] for desc in cursor.description]
    return dict(zip(columns, row))


def save_character(username: str, **kwargs):
    """
    保存或更新人物档案

    参数说明：
        username (str): 用户名，作为主键
        **kwargs: 人物属性字段，支持的键包括：
            name, age, gender, location, catchphrases,
            personality, hobbies, relationship, occupation

    异常：
        sqlite3.Error: 数据库操作失败时抛出
    """
    conn = _get_connection()
    allowed = [
        "name", "age", "gender", "location", "catchphrases",
        "personality", "hobbies", "relationship", "occupation", "accent",
        "character_summary", "summary_hash",
    ]
    fields = [k for k in allowed if k in kwargs]
    if not fields:
        conn.close()
        return

    insert_vals = [username] + [kwargs[f] for f in fields]
    update_vals = [kwargs[f] for f in fields]
    all_vals = insert_vals + update_vals

    conn.execute(
        f"INSERT INTO characters (username, {', '.join(fields)}) "
        f"VALUES (?, {', '.join(['?'] * len(fields))}) "
        f"ON CONFLICT(username) DO UPDATE SET {', '.join(f'{f} = ?' for f in fields)}",
        all_vals,
    )
    conn.commit()
    conn.close()


def get_chat_context(username: str) -> str:
    """
    获取用户的聊天上下文摘要

    参数说明：
        username (str): 用户名

    返回值：
        str: 聊天摘要文本，若无记录则返回空字符串
    """
    conn = _get_connection()
    cursor = conn.execute(
        "SELECT summary FROM chat_context WHERE username = ?", (username,)
    )
    row = cursor.fetchone()
    conn.close()
    return row[0] if row and row[0] else ""


def update_chat_context(username: str, summary: str):
    """
    更新用户的聊天上下文摘要（保留 turns 不被清空）。

    参数说明：
        username (str): 用户名
        summary (str): 聊天摘要文本

    处理流程：
        1. 若用户无记录则插入新记录
        2. 若已有记录则更新摘要和更新时间，保留原有 turns
    """
    conn = _get_connection()
    conn.execute(
        """INSERT INTO chat_context (username, summary, turns, updated_at)
           VALUES (?, ?, '', CURRENT_TIMESTAMP)
           ON CONFLICT(username) DO UPDATE SET summary = excluded.summary, updated_at = CURRENT_TIMESTAMP""",
        (username, summary),
    )
    conn.commit()
    conn.close()


WIZARD_FIELDS = ["age", "occupation", "relationship", "personality", "accent"]


def is_character_complete(username: str) -> bool:
    """
    判断人物的向导字段是否已全部采集完成

    参数说明：
        username (str): 用户名

    返回值：
        bool: 所有向导字段均已填写则返回 True，否则返回 False
    """
    char = get_character(username)
    if not char:
        return False
    return all(char.get(field) is not None for field in WIZARD_FIELDS)


def get_missing_wizard_fields(username: str) -> list:
    """
    获取还未填写的向导字段列表

    参数说明：
        username (str): 用户名

    返回值：
        list: 缺失向导字段名列表；全部完成则返回空列表
    """
    char = get_character(username)
    if not char:
        return list(WIZARD_FIELDS)
    return [field for field in WIZARD_FIELDS if not char.get(field)]


def get_missing_fields(username: str) -> list:
    """
    判断人物的身份特征是否已全部采集完成

    参数说明：
        username (str): 用户名

    返回值：
        bool: 所有字段均已填写则返回 True，否则返回 False
    """
    char = get_character(username)
    if not char:
        return False
    return all(char.get(field) is not None for field in CHARACTER_FIELDS)


def get_missing_fields(username: str) -> list:
    """
    获取还未填写的人物特征字段列表

    参数说明：
        username (str): 用户名

    返回值：
        list: 缺失字段名列表，如 ["name", "age"]；全部完成则返回空列表
    """
    char = get_character(username)
    if not char:
        return list(CHARACTER_FIELDS)
    return [field for field in CHARACTER_FIELDS if not char.get(field)]


def next_missing_field(username: str) -> str:
    """
    随机返回一个还未填写的人物特征字段

    参数说明：
        username (str): 用户名

    返回值：
        str: 缺失字段名；若全部完成则返回空字符串
    """
    missing = get_missing_fields(username)
    if not missing:
        return ""
    return random.choice(missing)


def save_character_field(username: str, field: str, value):
    """
    保存单个人物特征字段

    参数说明：
        username (str): 用户名
        field (str): 字段名（如 "name", "age"）
        value: 字段值
    """
    if field not in CHARACTER_FIELDS:
        return
    save_character(username, **{field: value})


def save_user_media(username: str, image_path: str, audio_path: str):
    """
    保存用户图片和音频的路径信息

    参数说明：
        username (str): 用户名
        image_path (str): 图片文件路径
        audio_path (str): 音频文件路径
    """
    conn = _get_connection()
    conn.execute(
        """INSERT INTO user_media (username, image_path, audio_path, created_at)
           VALUES (?, ?, ?, CURRENT_TIMESTAMP)
           ON CONFLICT(username) DO UPDATE SET image_path = ?, audio_path = ?""",
        (username, image_path, audio_path, image_path, audio_path),
    )
    conn.commit()
    conn.close()


def get_user_media(username: str) -> dict:
    """
    获取用户的图片和音频路径

    参数说明：
        username (str): 用户名

    返回值：
        dict: 包含 image_path 和 audio_path 的字典；若不存在则返回空字典
    """
    conn = _get_connection()
    cursor = conn.execute(
        "SELECT image_path, audio_path FROM user_media WHERE username = ?", (username,)
    )
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"image_path": row[0], "audio_path": row[1]}
    return {}


def compute_character_hash(character: dict) -> str:
    """计算人物字段的哈希值，用于判断是否变化"""
    labels = CHARACTER_FIELD_LABELS
    parts = [f"{k}:{character.get(k, '')}" for k in labels]
    return hashlib.md5("|".join(parts).encode()).hexdigest()


def save_character_summary(username: str, summary: str, character: dict):
    """保存 LLM 生成的人物整体描述到数据库"""
    summary_hash = compute_character_hash(character)
    save_character(username, character_summary=summary, summary_hash=summary_hash)


def get_character_summary(username: str):
    """获取人物整体描述和对应的字段哈希"""
    char = get_character(username)
    return (char.get("character_summary", ""), char.get("summary_hash", "")) if char else ("", "")


CONTEXT_MAX_ROUNDS = 5  # 上下文最多保留的对话轮次数


def append_chat_turn(username: str, user_text: str, reply_text: str):
    """
    追加一轮对话到 turns 缓存

    参数说明：
        username (str): 用户名
        user_text (str): 用户输入文本
        reply_text (str): AI回复文本
    """
    conn = _get_connection()
    turn = f"{user_text}|{reply_text}"

    # 读取现有 turns
    cursor = conn.execute("SELECT turns FROM chat_context WHERE username = ?", (username,))
    row = cursor.fetchone()

    if row and row[0]:
        turns = row[0].split("\n")
        turns.append(turn)
    else:
        turns = [turn]

    turns_text = "\n".join(turns)
    conn.execute(
        """INSERT INTO chat_context (username, summary, turns, updated_at)
           VALUES (?, '', ?, CURRENT_TIMESTAMP)
           ON CONFLICT(username) DO UPDATE SET turns = excluded.turns, updated_at = CURRENT_TIMESTAMP""",
        (username, turns_text),
    )
    conn.commit()
    conn.close()


def get_chat_turns(username: str) -> list:
    """
    获取对话轮次缓存

    参数说明：
        username (str): 用户名

    返回值：
        list: 轮次字符串列表，每轮格式为 "user_text|reply_text"
    """
    conn = _get_connection()
    cursor = conn.execute(
        "SELECT turns FROM chat_context WHERE username = ?", (username,)
    )
    row = cursor.fetchone()
    conn.close()
    if row and row[0]:
        return row[0].split("\n")
    return []


def set_chat_turns(username: str, turns: list):
    """
    设置对话轮次缓存（用于归纳后截断，保留 summary 不被清空）。

    参数说明：
        username (str): 用户名
        turns (list): 轮次字符串列表
    """
    turns_text = "\n".join(turns)
    conn = _get_connection()
    conn.execute(
        """INSERT INTO chat_context (username, summary, turns, updated_at)
           VALUES (?, '', ?, CURRENT_TIMESTAMP)
           ON CONFLICT(username) DO UPDATE SET turns = excluded.turns, updated_at = CURRENT_TIMESTAMP""",
        (username, turns_text),
    )
    conn.commit()
    conn.close()
