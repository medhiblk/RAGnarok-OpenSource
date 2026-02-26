from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

Tier = Literal["primary", "advanced"]
LocalOrCloud = Literal["local", "cloud"]

DEFAULT_FALLBACK_MODEL_KEY = "deepseek-reasoner"


@dataclass(frozen=True)
class ModelRegistryEntry:
    model_key: str
    label: str
    provider: str
    model_name: str
    tier: Tier
    context_length: int
    supports_json: bool
    supports_tools: bool
    local_or_cloud: LocalOrCloud
    cost_tier: str = "free"


_REGISTRY_ENTRIES: Tuple[ModelRegistryEntry, ...] = (
    ModelRegistryEntry(
        model_key="deepseek-reasoner",
        label="DeepSeek Reasoner",
        provider="deepseek",
        model_name="deepseek-reasoner",
        tier="primary",
        context_length=64000,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="groq-mixtral-8x7b",
        label="Groq Mixtral 8x7B",
        provider="groq",
        model_name="mixtral-8x7b-32768",
        tier="primary",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="groq-llama4-maverick",
        label="Groq Llama 4 Maverick",
        provider="groq",
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
        tier="primary",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="groq-llama4-scout",
        label="Groq Llama 4 Scout",
        provider="groq",
        model_name="meta-llama/llama-4-scout-17b-16e-instruct",
        tier="primary",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="qwen2.5-14b-instruct",
        label="Qwen2.5 14B Instruct (Local)",
        provider="ollama",
        model_name="qwen2.5:14b-instruct",
        tier="primary",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="llama-3.1-70b-groq",
        label="Llama 3.1 70B (Groq)",
        provider="groq",
        model_name="llama-3.1-70b-versatile",
        tier="primary",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="nous-hermes-mixtral",
        label="Nous Hermes Mixtral",
        provider="ollama",
        model_name="nous-hermes2-mixtral",
        tier="primary",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="qwen2.5-7b-instruct",
        label="Qwen2.5 7B Instruct",
        provider="ollama",
        model_name="qwen2.5:7b-instruct",
        tier="advanced",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="qwen2.5-32b-instruct",
        label="Qwen2.5 32B Instruct",
        provider="ollama",
        model_name="qwen2.5:32b-instruct",
        tier="advanced",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="qwen2.5-72b-instruct",
        label="Qwen2.5 72B Instruct",
        provider="qwen",
        model_name="qwen2.5-72b-instruct",
        tier="advanced",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="qwen2.5-math",
        label="Qwen2.5 Math",
        provider="qwen",
        model_name="qwen2.5-math",
        tier="advanced",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="qwen2.5-coder",
        label="Qwen2.5 Coder",
        provider="qwen",
        model_name="qwen2.5-coder",
        tier="advanced",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="deepseek-chat",
        label="DeepSeek Chat",
        provider="deepseek",
        model_name="deepseek-chat",
        tier="advanced",
        context_length=64000,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="deepseek-coder",
        label="DeepSeek Coder",
        provider="deepseek",
        model_name="deepseek-coder",
        tier="advanced",
        context_length=64000,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="deepseek-r1-distill",
        label="DeepSeek R1 Distill",
        provider="groq",
        model_name="deepseek-r1-distill-llama-70b",
        tier="advanced",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="llama-3.1-8b",
        label="Llama 3.1 8B",
        provider="groq",
        model_name="llama-3.1-8b-instant",
        tier="advanced",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="llama-3-instruct",
        label="Llama 3 Instruct",
        provider="ollama",
        model_name="llama3:instruct",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="mistral-7b",
        label="Mistral 7B",
        provider="ollama",
        model_name="mistral:7b",
        tier="advanced",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="mixtral-8x7b-alt",
        label="Mixtral 8x7B (Alt)",
        provider="groq",
        model_name="mixtral-8x7b-32768",
        tier="advanced",
        context_length=32768,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="groq-qwen3-32b",
        label="Groq Qwen3 32B",
        provider="groq",
        model_name="qwen/qwen3-32b",
        tier="advanced",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="groq-kimi-k2-instruct",
        label="Groq Kimi K2 Instruct",
        provider="groq",
        model_name="moonshotai/kimi-k2-instruct",
        tier="advanced",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="groq-gpt-oss-120b",
        label="Groq GPT OSS 120B",
        provider="groq",
        model_name="openai/gpt-oss-120b",
        tier="advanced",
        context_length=131072,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="cloud",
    ),
    ModelRegistryEntry(
        model_key="mistral-nemo",
        label="Mistral Nemo",
        provider="ollama",
        model_name="mistral-nemo",
        tier="advanced",
        context_length=32000,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="openhermes-mistral",
        label="OpenHermes Mistral",
        provider="ollama",
        model_name="openhermes",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="phi-3-mini",
        label="Phi-3 Mini",
        provider="ollama",
        model_name="phi3:mini",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="phi-3-medium",
        label="Phi-3 Medium",
        provider="ollama",
        model_name="phi3:medium",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="yi-9b",
        label="Yi 9B",
        provider="ollama",
        model_name="yi:9b",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="yi-34b",
        label="Yi 34B",
        provider="ollama",
        model_name="yi:34b",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="openchat-3.5",
        label="OpenChat 3.5",
        provider="ollama",
        model_name="openchat:3.5",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
    ModelRegistryEntry(
        model_key="zephyr-7b",
        label="Zephyr 7B",
        provider="ollama",
        model_name="zephyr:7b",
        tier="advanced",
        context_length=8192,
        supports_json=True,
        supports_tools=False,
        local_or_cloud="local",
    ),
)

MODEL_REGISTRY: Dict[str, ModelRegistryEntry] = {
    entry.model_key.lower(): entry for entry in _REGISTRY_ENTRIES
}


def get_model_registry() -> Dict[str, ModelRegistryEntry]:
    return dict(MODEL_REGISTRY)


def get_models_by_tier(tier: Tier) -> List[ModelRegistryEntry]:
    return [entry for entry in _REGISTRY_ENTRIES if entry.tier == tier]


def resolve_model_key(model_key_or_name: str | None) -> Optional[ModelRegistryEntry]:
    value = str(model_key_or_name or "").strip()
    if not value:
        return None

    direct = MODEL_REGISTRY.get(value.lower())
    if direct is not None:
        return direct

    lowered = value.lower()
    for entry in _REGISTRY_ENTRIES:
        if entry.model_name.lower() == lowered:
            return entry
    return None


__all__ = [
    "DEFAULT_FALLBACK_MODEL_KEY",
    "MODEL_REGISTRY",
    "ModelRegistryEntry",
    "get_model_registry",
    "get_models_by_tier",
    "resolve_model_key",
]
