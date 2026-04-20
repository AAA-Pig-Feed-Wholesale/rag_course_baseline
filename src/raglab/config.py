from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml
from dotenv import load_dotenv


def _resolve_env_value(value: str) -> str:
    """解析形如 ${ENV_NAME} 的字符串；非该格式则原样返回。"""
    if value.startswith("${") and value.endswith("}"):
        key = value[2:-1].strip()
        return os.getenv(key, "")
    return value


def resolve_env_placeholders(payload: Any) -> Any:
    """递归解析配置中的环境变量占位符。"""
    if isinstance(payload, dict):
        return {k: resolve_env_placeholders(v) for k, v in payload.items()}
    if isinstance(payload, list):
        return [resolve_env_placeholders(v) for v in payload]
    if isinstance(payload, str):
        return _resolve_env_value(payload)
    return payload


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    深度合并配置：
    - dict 与 dict 递归合并
    - 非 dict 类型由 override 覆盖
    """
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """读取单个 YAML 配置文件。"""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_config(config_path: str | Path, override_paths: Iterable[str | Path] | None = None) -> Dict[str, Any]:
    """
    加载配置主文件 + 覆盖文件，并进行环境变量解析。
    最终返回一个可直接运行的配置 dict。
    """
    load_dotenv(override=False)
    config = load_yaml(config_path)
    for override_path in override_paths or []:
        config = deep_merge(config, load_yaml(override_path))
    config = resolve_env_placeholders(config)
    config["_meta"] = {
        "config_path": str(Path(config_path).resolve()),
        "override_paths": [str(Path(p).resolve()) for p in (override_paths or [])],
    }
    return config


def ensure_runtime_dirs(config: Dict[str, Any]) -> None:
    """提前创建运行期目录，避免后续写日志/索引时报路径不存在错误。"""
    paths = config.get("paths", {})
    for key in ("output_dir", "index_dir", "log_dir"):
        raw_path = paths.get(key)
        if raw_path:
            Path(raw_path).mkdir(parents=True, exist_ok=True)
