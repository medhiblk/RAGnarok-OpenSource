from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

_SECRET_PLACEHOLDER_TOKENS = (
    "your-api-key",
    "your_key_here",
    "replace-me",
    "changeme",
    "example",
    "dummy",
    "<",
    ">",
)


@dataclass(frozen=True)
class ProviderConfig:
    provider_id: str
    required_env_vars: Tuple[str, ...]
    optional_env_vars: Tuple[str, ...]
    default_base_url: str
    base_url_env_var: str
    enabled_if_env_present: bool = True
    required_env_any_of: Tuple[Tuple[str, ...], ...] = ()


_CLOUD_PROVIDER_CONFIGS: Tuple[ProviderConfig, ...] = (
    ProviderConfig(
        provider_id="openai",
        required_env_vars=("OPENAI_API_KEY",),
        optional_env_vars=(
            "OPENAI_BASE_URL",
            "OPENAI_MODEL_TEXT",
            "OPENAI_MODEL_FAST",
            "OPENAI_MODEL_VISION",
            "LLM_HTTP_TIMEOUT",
        ),
        default_base_url="https://api.openai.com/v1",
        base_url_env_var="OPENAI_BASE_URL",
    ),
    ProviderConfig(
        provider_id="groq",
        required_env_vars=("GROQ_API_KEY",),
        optional_env_vars=(
            "GROQ_BASE_URL",
            "GROQ_MODEL_TEXT",
            "GROQ_MODEL_FAST",
            "LLM_HTTP_TIMEOUT",
        ),
        default_base_url="https://api.groq.com/openai/v1",
        base_url_env_var="GROQ_BASE_URL",
    ),
    ProviderConfig(
        provider_id="deepseek",
        required_env_vars=("DEEPSEEK_API_KEY",),
        optional_env_vars=(
            "DEEPSEEK_BASE_URL",
            "DEEPSEEK_MODEL_TEXT",
            "DEEPSEEK_MODEL_FAST",
            "LLM_HTTP_TIMEOUT",
        ),
        default_base_url="https://api.deepseek.com/v1",
        base_url_env_var="DEEPSEEK_BASE_URL",
    ),
    ProviderConfig(
        provider_id="mistral",
        required_env_vars=("MISTRAL_API_KEY",),
        optional_env_vars=(
            "MISTRAL_BASE_URL",
            "MISTRAL_MODEL_TEXT",
            "MISTRAL_MODEL_FAST",
            "LLM_HTTP_TIMEOUT",
        ),
        default_base_url="https://api.mistral.ai/v1",
        base_url_env_var="MISTRAL_BASE_URL",
    ),
    ProviderConfig(
        provider_id="anthropic",
        required_env_vars=("ANTHROPIC_API_KEY",),
        optional_env_vars=(
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_MODEL_TEXT",
            "ANTHROPIC_MODEL_FAST",
            "LLM_HTTP_TIMEOUT",
        ),
        default_base_url="https://api.anthropic.com/v1",
        base_url_env_var="ANTHROPIC_BASE_URL",
    ),
    ProviderConfig(
        provider_id="gemini",
        required_env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        optional_env_vars=(
            "GEMINI_BASE_URL",
            "GEMINI_MODEL_TEXT",
            "GEMINI_MODEL_FAST",
            "GEMINI_MODEL_VISION",
            "LLM_HTTP_TIMEOUT",
        ),
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        base_url_env_var="GEMINI_BASE_URL",
        required_env_any_of=(("GEMINI_API_KEY", "GOOGLE_API_KEY"),),
    ),
)

_CLOUD_PROVIDER_MAP: Dict[str, ProviderConfig] = {item.provider_id: item for item in _CLOUD_PROVIDER_CONFIGS}


def _normalize_provider(provider: str | None) -> str:
    return str(provider or "").strip().lower()


def _is_placeholder_secret(value: str) -> bool:
    raw = str(value or "").strip().lower()
    if not raw:
        return False
    return any(token in raw for token in _SECRET_PLACEHOLDER_TOKENS)


def _has_real_secret(value: str) -> bool:
    raw = str(value or "").strip()
    return bool(raw) and not _is_placeholder_secret(raw)


def get_cloud_provider_ids() -> Tuple[str, ...]:
    return tuple(item.provider_id for item in _CLOUD_PROVIDER_CONFIGS)


def get_cloud_provider_registry() -> Dict[str, ProviderConfig]:
    return dict(_CLOUD_PROVIDER_MAP)


def get_cloud_provider_env_inventory() -> Dict[str, Dict[str, Any]]:
    inventory: Dict[str, Dict[str, Any]] = {}
    for provider_id, item in _CLOUD_PROVIDER_MAP.items():
        inventory[provider_id] = {
            "provider_id": provider_id,
            "required_env": list(item.required_env_vars),
            "optional_env": list(item.optional_env_vars),
            "default_base_url": item.default_base_url,
            "base_url_env_var": item.base_url_env_var,
            "enabled_if_env_present": bool(item.enabled_if_env_present),
        }
    return inventory


def get_provider_config(provider: str | None) -> Optional[ProviderConfig]:
    return _CLOUD_PROVIDER_MAP.get(_normalize_provider(provider))


def resolve_provider_base_url(provider: str | None, *, env: Optional[Mapping[str, str]] = None) -> str:
    item = get_provider_config(provider)
    if item is None:
        return ""
    source = env or os.environ
    explicit = str(source.get(item.base_url_env_var, "") or "").strip()
    return explicit or item.default_base_url


def resolve_provider_env_state(
    provider: str | None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    item = get_provider_config(provider)
    normalized = _normalize_provider(provider)
    if item is None:
        return {
            "provider": normalized,
            "configured": False,
            "available": False,
            "missing_env": [],
            "configured_via": None,
            "reason": "UNKNOWN_PROVIDER",
        }

    source = env or os.environ
    missing_env: list[str] = []
    configured_via: str | None = None

    if item.required_env_any_of:
        for group in item.required_env_any_of:
            found = None
            for env_name in group:
                if _has_real_secret(str(source.get(env_name, "") or "")):
                    found = env_name
                    break
            if found:
                configured_via = configured_via or found
                continue
            missing_env.extend(group)
    else:
        for env_name in item.required_env_vars:
            if _has_real_secret(str(source.get(env_name, "") or "")):
                configured_via = configured_via or env_name
                continue
            missing_env.append(env_name)

    configured = not missing_env
    if not configured:
        return {
            "provider": item.provider_id,
            "configured": False,
            "available": False,
            "missing_env": sorted(set(missing_env), key=lambda v: v.lower()),
            "configured_via": configured_via,
            "reason": "MISSING_ENV",
        }

    return {
        "provider": item.provider_id,
        "configured": True,
        "available": bool(item.enabled_if_env_present),
        "missing_env": [],
        "configured_via": configured_via,
        "reason": "READY",
    }
