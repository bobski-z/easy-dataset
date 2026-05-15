#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
版本信息模块

功能说明：
    本模块从pyproject.toml读取项目版本号和作者信息，提供统一的
    版本查询接口。

主要功能：
    - get_version: 获取项目版本号
    - get_author: 获取项目作者信息
    - __version__: 项目版本号常量
    - __author__: 项目作者常量

创建日期：2026-04-20
最后修改：2026-05-08
"""

__all__ = ["__version__", "__author__", "get_version", "get_author"]

from functools import lru_cache
from pathlib import Path

import tomllib

_PROJECT_ROOT = Path(__file__).resolve().parent
_PYPROJECT_TOML = _PROJECT_ROOT / "pyproject.toml"


@lru_cache(maxsize=1)
def _load_pyproject() -> dict:
    if not _PYPROJECT_TOML.exists():
        raise FileNotFoundError(f"pyproject.toml not found at {_PYPROJECT_TOML}")
    with open(_PYPROJECT_TOML, "rb") as f:
        return tomllib.load(f)


def get_version() -> str:
    data = _load_pyproject()
    return data.get("project", {}).get("version", "0.0.0")


def get_author() -> str:
    data = _load_pyproject()
    authors = data.get("project", {}).get("authors", [])
    if authors:
        author = authors[0]
        name = author.get("name", "")
        return f"睿新健康科技研究院-{name}" if name else "睿新健康科技研究院"
    maintainers = data.get("project", {}).get("maintainers", [])
    if maintainers:
        return maintainers[0].get("name", "睿新健康科技研究院")
    return "睿新健康科技研究院"


__version__ = get_version()
__author__ = get_author()
