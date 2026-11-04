"""提供方预设：统一固定基础 URL 和默认模型的位置。

学生无需输入基础 URL，只需按名称选择提供方、粘贴密钥，并可选择指定模型：

    LLM_PROVIDER=deepseek          # which provider - base URL is predefined below
    LLM_API_KEY=sk-...             # your key for that provider
    LLM_MODEL=deepseek-v4-pro      # optional; omit to use the default below

其他内容（兼容 OpenAI 的基础 URL 和默认模型）都在此处按提供方预先定义，不属于用户设置。本表是本章
唯一指定端点的位置：如果 Notebook 中硬编码端点，每次变更都必须同步编辑所有 Notebook，否则就会
导致一半 Notebook 仍指向已迁移的主机。

各提供方字段：
  - ``client``        用于构建客户端的类。兼容 OpenAI 的主机（openai、deepseek、openrouter，
                      以及任何 vLLM/LM-Studio/GLM 端点）都共用一个 OpenAI 客户端，仅
                      ``base_url`` 不同。
  - ``base_url``      固定端点。``None`` 表示使用客户端的原生默认值（OpenAI 自有 URL、
                      Anthropic、Google）。
  - ``default_model`` 未设置 ``LLM_MODEL`` 时使用的模型。
"""

from __future__ import annotations

PROVIDER_PRESETS: dict[str, dict[str, str | None]] = {
    "deepseek": {
        "client": "openai",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-v4-pro",
    },
    "openrouter": {
        "client": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "deepseek/deepseek-chat-v3.1",
    },
    "openai": {
        "client": "openai",
        "base_url": None,
        "default_model": "gpt-4.1-mini",
    },
    "anthropic": {
        "client": "anthropic",
        "base_url": None,
        "default_model": "claude-sonnet-4-20250514",
    },
    "google": {
        "client": "google",
        "base_url": None,
        "default_model": "gemini-2.5-flash",
    },
    "ollama": {
        "client": "ollama",
        "base_url": "http://localhost:11434",
        "default_model": "qwen3:8b",
    },
    "mock": {
        "client": "mock",
        "base_url": None,
        "default_model": "mock-model",
    },
}

# 用户可以在 LLM_PROVIDER 中指定的提供方；此顺序用于组织提示消息。
SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(PROVIDER_PRESETS)
