#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config包初始化文件

包说明：
    config包是AI亲情陪护系统服务端的配置管理模块，包含所有服务相关的
    配置参数，如API地址、端口、密钥、模型路径等。

模块说明：
    - config: 配置文件，存储各类服务地址、密钥、路径等配置信息

使用示例：
    from server.config.config import API_HOST, API_PORT

    # 或直接导入整个配置模块
    from server.config import config

版本信息：
    __version__: 包版本号，当前版本 1.0.0
    __author__: 开发者名称/团队名称

创建日期：2026-04-20
最后修改：2026-04-20
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from _version import __version__, __author__

__version__ = __version__
__author__ = "AI亲情陪护系统"
