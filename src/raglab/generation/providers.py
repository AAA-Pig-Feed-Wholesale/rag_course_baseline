from __future__ import annotations

import os
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from raglab.generation.base import BaseGenerator, GenerationOutput


class OpenAICompatibleGenerator(BaseGenerator):
    """
    OpenAI 兼容接口的生成器封装。
    适用于 qwen / deepseek 这类提供 OpenAI 风格 Chat Completions API 的服务。
    """

    def __init__(self, model_name: str, base_url: str, api_key: str, gen_cfg: Dict[str, Any]):
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = float(gen_cfg.get("temperature", 0.2))
        self.max_tokens = int(gen_cfg.get("max_tokens", 512))
        self.top_p = float(gen_cfg.get("top_p", 0.9))
        self.timeout = int(gen_cfg.get("timeout", 60))

        # 优先使用显式参数 top_p，避免新版 langchain-openai 的 warning。
        # 若本地版本不支持显式 top_p，则回退到 model_kwargs 方案。
        try:
            self.client = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
                top_p=self.top_p,
            )
        except TypeError:
            self.client = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
                model_kwargs={"top_p": self.top_p},
            )

    def generate(self, prompt: str, system_prompt: str | None = None) -> GenerationOutput:
        """统一输入输出格式，便于上层 pipeline 无差别切换模型。"""
        sys_prompt = system_prompt or "You are a helpful assistant."
        response = self.client.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=prompt)])
        text = response.content if isinstance(response.content, str) else str(response.content)
        metadata = {
            "model": self.model_name,
            "base_url": self.base_url,
            "response_metadata": getattr(response, "response_metadata", {}),
        }
        return GenerationOutput(text=text, metadata=metadata)


def create_generator(config: Dict[str, Any]) -> BaseGenerator:
    """
    通过配置创建生成器：
    - generation.model 决定模型名
    - generation.model_routes 决定模型到 provider 的路由
    - generation.providers 决定 base_url + api_key_env
    """
    gen_cfg = config.get("generation", {})
    model_name = str(gen_cfg.get("model", "qwen-plus"))
    providers = gen_cfg.get("providers", {})
    model_routes = gen_cfg.get("model_routes", {})
    default_provider = gen_cfg.get("default_provider", "qwen")

    provider_key = model_routes.get(model_name, default_provider)
    provider_cfg = providers.get(provider_key)
    if not provider_cfg:
        raise ValueError(f"Provider '{provider_key}' is not configured for model '{model_name}'.")

    api_key_env = provider_cfg.get("api_key_env", "")
    api_key = os.getenv(api_key_env, "")
    if not api_key:
        # 明确指出缺失的环境变量，方便组员快速定位配置问题。
        raise ValueError(
            f"Missing API key env var '{api_key_env}' for model '{model_name}'. "
            "Please set it in .env."
        )

    base_url = provider_cfg.get("base_url")
    if not base_url:
        raise ValueError(f"Missing base_url for provider '{provider_key}'.")

    return OpenAICompatibleGenerator(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        gen_cfg=gen_cfg,
    )
