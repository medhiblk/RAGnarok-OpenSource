# Config_And_Entry/llm_loader.py

from __future__ import annotations

from copy import copy
from datetime import datetime, timezone
import logging
import os
from typing import Any, Dict, Iterable, Optional, Tuple

import requests

from Config_And_Entry.config import TeslaFinanceConfig, get_default_config
from Config_And_Entry.llm_interface import LLMInterface
from Config_And_Entry.provider_config import (
    get_cloud_provider_env_inventory,
    get_cloud_provider_ids,
    resolve_provider_base_url,
    resolve_provider_env_state,
)

logger = logging.getLogger("tesla_rag.llm_loader")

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

_STRICT_CLOUD_REQUIRED_PROVIDERS = get_cloud_provider_ids()

_CLOUD_PROVIDER_INVENTORY = get_cloud_provider_env_inventory()
_CLOUD_PROVIDER_DEFAULT_MODEL_ATTR: Dict[str, str] = {
    "openai": "model_text",
    "anthropic": "anthropic_model_text",
    "gemini": "gemini_model_text",
    "mistral": "mistral_model_text",
    "groq": "groq_model_text",
    "deepseek": "deepseek_model_text",
}

_PROVIDER_ENV_REGISTRY: Dict[str, Dict[str, Any]] = {
    provider: {
        "required_env": tuple(raw.get("required_env", [])),
        "optional_env": tuple(raw.get("optional_env", [])),
        "default_model_attr": _CLOUD_PROVIDER_DEFAULT_MODEL_ATTR.get(provider, ""),
        "supports_connectivity_probe": bool(provider == "groq"),
        "enabled_if_env_present": bool(raw.get("enabled_if_env_present", True)),
        "default_base_url": str(raw.get("default_base_url", "") or ""),
    }
    for provider, raw in _CLOUD_PROVIDER_INVENTORY.items()
}
_PROVIDER_ENV_REGISTRY.update(
    {
        "cohere": {
            "required_env": ("COHERE_API_KEY",),
            "optional_env": ("COHERE_ENDPOINT", "COHERE_MODEL", "LLM_HTTP_TIMEOUT"),
            "default_model_attr": "cohere_model",
            "supports_connectivity_probe": False,
            "enabled_if_env_present": True,
        },
        "qwen": {
            "required_env": ("QWEN_API_KEY|DASHSCOPE_API_KEY",),
            "optional_env": ("QWEN_BASE_URL", "DASHSCOPE_BASE_URL", "QWEN_MODEL_TEXT", "QWEN_MODEL_FAST", "LLM_HTTP_TIMEOUT"),
            "default_model_attr": "qwen_model_text",
            "supports_connectivity_probe": False,
            "enabled_if_env_present": True,
        },
        "ollama": {
            "required_env": (),
            "optional_env": ("OLLAMA_URL", "OLLAMA_MODEL"),
            "default_model_attr": "ollama_model",
            "supports_connectivity_probe": False,
            "enabled_if_env_present": True,
        },
    }
)

_PROVIDER_BASE_URL_ATTR: Dict[str, str] = {
    "openai": "openai_base_url",
    "groq": "groq_base_url",
    "deepseek": "deepseek_base_url",
    "mistral": "mistral_base_url",
    "anthropic": "anthropic_base_url",
    "gemini": "gemini_base_url",
}

_PROVIDER_DEFAULT_BASE_URL: Dict[str, str] = {
    provider: str(raw.get("default_base_url", "") or "")
    for provider, raw in _CLOUD_PROVIDER_INVENTORY.items()
}


def normalize_llm_mode(mode: Optional[str]) -> str:
    raw = (mode or "").strip().lower()
    if not raw:
        return "ollama"
    if "deepseek" in raw:
        return "deepseek"
    if raw.startswith("qwen2") or raw.startswith("qwen1.5") or raw.startswith("qwq"):
        return "ollama"
    if raw == "qwen" or raw.startswith("qwen-"):
        return "qwen"
    if "groq" in raw:
        return "groq"
    if any(keyword in raw for keyword in ("openai", "gpt", "turbo", "o1", "o3", "o4")):
        return "openai"
    if "mistral" in raw:
        return "mistral"
    if any(keyword in raw for keyword in ("gemini", "google")):
        return "gemini"
    if "cohere" in raw or "command-r" in raw:
        return "cohere"
    if any(keyword in raw for keyword in ("anthropic", "claude")):
        return "anthropic"
    if any(keyword in raw for keyword in ("ollama", "local", "llama")):
        return "ollama"
    return raw


def _is_cloud_mode(config: TeslaFinanceConfig) -> bool:
    return str(getattr(config, "deployment_mode", "local")).strip().lower() == "cloud"


def _is_likely_local_qwen_model(raw_value: str) -> bool:
    value = str(raw_value or "").strip().lower()
    if not value or not value.startswith("qwen"):
        return False
    api_variants = {"qwen", "qwen-plus", "qwen-turbo", "qwen-max", "qwen-long"}
    return value not in api_variants


def _is_placeholder_secret(value: str) -> bool:
    raw = str(value or "").strip().lower()
    if not raw:
        return False
    return any(token in raw for token in _SECRET_PLACEHOLDER_TOKENS)


def _has_real_secret(value: str) -> bool:
    raw = str(value or "").strip()
    if not raw:
        return False
    return not _is_placeholder_secret(raw)


def _provider_secret_value(config: TeslaFinanceConfig, normalized_provider: str) -> str:
    if normalized_provider == "openai":
        return str(getattr(config, "openai_api_key", "") or "")
    if normalized_provider == "mistral":
        return str(getattr(config, "mistral_api_key", "") or "")
    if normalized_provider == "gemini":
        return str(getattr(config, "gemini_api_key", "") or "")
    if normalized_provider == "cohere":
        return str(getattr(config, "cohere_api_key", "") or "")
    if normalized_provider == "anthropic":
        return str(getattr(config, "anthropic_api_key", "") or "")
    if normalized_provider == "groq":
        return str(getattr(config, "groq_api_key", "") or "")
    if normalized_provider == "deepseek":
        return str(getattr(config, "deepseek_api_key", "") or "")
    if normalized_provider == "qwen":
        return str(getattr(config, "qwen_api_key", "") or "")
    return ""


def _provider_configured_via(config: TeslaFinanceConfig, normalized_provider: str) -> str:
    if normalized_provider in _STRICT_CLOUD_REQUIRED_PROVIDERS:
        state = resolve_provider_env_state(normalized_provider)
        configured_via = str(state.get("configured_via", "") or "").strip()
        if configured_via:
            return configured_via
        required_env = _required_env_list_for_provider(normalized_provider)
        return "|".join(required_env) if required_env else ""

    if normalized_provider == "gemini":
        if _has_real_secret(os.getenv("GEMINI_API_KEY", "")):
            return "GEMINI_API_KEY"
        if _has_real_secret(os.getenv("GOOGLE_API_KEY", "")):
            return "GOOGLE_API_KEY"
        return "GEMINI_API_KEY|GOOGLE_API_KEY"

    if normalized_provider == "qwen":
        if _has_real_secret(os.getenv("QWEN_API_KEY", "")):
            return "QWEN_API_KEY"
        if _has_real_secret(os.getenv("DASHSCOPE_API_KEY", "")):
            return "DASHSCOPE_API_KEY"
        return "QWEN_API_KEY|DASHSCOPE_API_KEY"

    registry = _PROVIDER_ENV_REGISTRY.get(normalized_provider, {})
    required_env = registry.get("required_env") or ()
    if not required_env:
        return ""
    return str(required_env[0])


def _mask_secret(text: str, secret: str) -> str:
    raw = str(text or "")
    token = str(secret or "").strip()
    if token:
        raw = raw.replace(token, "***")
    return raw


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _provider_connectivity_timeout_seconds() -> int:
    raw = str(os.getenv("LLM_PROVIDER_CONNECTIVITY_TIMEOUT", "4")).strip()
    try:
        value = int(raw)
    except Exception:
        value = 4
    return max(value, 1)


def _provider_base_url(config: TeslaFinanceConfig, provider: str) -> str:
    attr = _PROVIDER_BASE_URL_ATTR.get(provider, "")
    default_url = _PROVIDER_DEFAULT_BASE_URL.get(provider, "")
    if attr:
        value = str(getattr(config, attr, "") or "").strip()
        if value:
            return value
    if provider in _STRICT_CLOUD_REQUIRED_PROVIDERS:
        resolved = resolve_provider_base_url(provider)
        if resolved:
            return resolved
    return default_url


def _extract_model_ids_from_payload(payload: Any) -> list[str]:
    models: list[str] = []
    if isinstance(payload, dict):
        data = payload.get("data")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    model_id = str(item.get("id", "")).strip()
                    if model_id:
                        models.append(model_id)
        alt = payload.get("models")
        if isinstance(alt, list):
            for item in alt:
                if isinstance(item, dict):
                    model_id = str(item.get("name", "") or item.get("id", "")).strip()
                    if model_id:
                        models.append(model_id)
    return sorted(set(models))


def _probe_openai_compatible_models(*, base_url: str, api_key: str, timeout_seconds: int) -> Tuple[bool, str, list[str]]:
    endpoint = f"{base_url.rstrip('/')}/models"
    try:
        response = requests.get(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
        )
        if response.status_code >= 400:
            body_preview = _mask_secret(response.text[:220], api_key)
            return False, f"http_{response.status_code}: {body_preview}", []
        payload = response.json() if response.content else {}
        return True, "", _extract_model_ids_from_payload(payload)
    except Exception as exc:
        return False, _mask_secret(str(exc), api_key), []


def _probe_anthropic_models(*, base_url: str, api_key: str, timeout_seconds: int) -> Tuple[bool, str, list[str]]:
    endpoint = f"{base_url.rstrip('/')}/models"
    try:
        response = requests.get(
            endpoint,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            timeout=timeout_seconds,
        )
        if response.status_code >= 400:
            body_preview = _mask_secret(response.text[:220], api_key)
            return False, f"http_{response.status_code}: {body_preview}", []
        payload = response.json() if response.content else {}
        return True, "", _extract_model_ids_from_payload(payload)
    except Exception as exc:
        return False, _mask_secret(str(exc), api_key), []


def _probe_gemini_models(*, base_url: str, api_key: str, timeout_seconds: int) -> Tuple[bool, str, list[str]]:
    endpoint = f"{base_url.rstrip('/')}/models"
    try:
        response = requests.get(endpoint, params={"key": api_key}, timeout=timeout_seconds)
        if response.status_code >= 400:
            body_preview = _mask_secret(response.text[:220], api_key)
            return False, f"http_{response.status_code}: {body_preview}", []
        payload = response.json() if response.content else {}
        return True, "", _extract_model_ids_from_payload(payload)
    except Exception as exc:
        return False, _mask_secret(str(exc), api_key), []


def _required_env_list_for_provider(provider: str) -> list[str]:
    registry = _PROVIDER_ENV_REGISTRY.get(provider, {})
    required = registry.get("required_env") or ()
    parsed: list[str] = []
    seen: set[str] = set()
    for item in required:
        raw = str(item).strip()
        if not raw:
            continue
        tokens = [part.strip() for part in raw.split("|") if part.strip()]
        for token in tokens:
            lowered = token.lower()
            if lowered in seen:
                continue
            seen.add(lowered)
            parsed.append(token)
    return parsed


def get_cloud_required_providers() -> Tuple[str, ...]:
    return tuple(_STRICT_CLOUD_REQUIRED_PROVIDERS)


def provider_is_configured(
    config: Optional[TeslaFinanceConfig],
    provider: str,
) -> Tuple[bool, str]:
    cfg = config or get_default_config()
    normalized = normalize_llm_mode(provider)

    if normalized == "ollama":
        if _is_cloud_mode(cfg):
            return False, "DISABLED_IN_CLOUD"
        return True, ""

    if normalized in _STRICT_CLOUD_REQUIRED_PROVIDERS:
        state = resolve_provider_env_state(normalized)
        configured = bool(state.get("configured", False))
        configured_via = str(state.get("configured_via", "") or "").strip()
        if configured:
            return True, configured_via or _provider_configured_via(cfg, normalized)
        return False, configured_via or _provider_configured_via(cfg, normalized)

    registry = _PROVIDER_ENV_REGISTRY.get(normalized)
    if registry is None:
        return False, "UNKNOWN_PROVIDER"

    secret_value = _provider_secret_value(cfg, normalized)
    if _has_real_secret(secret_value):
        return True, _provider_configured_via(cfg, normalized)
    return False, _provider_configured_via(cfg, normalized)


def get_provider_env_inventory(*, include_local: bool = True) -> Dict[str, Dict[str, Any]]:
    inventory: Dict[str, Dict[str, Any]] = {}
    for provider, raw in _PROVIDER_ENV_REGISTRY.items():
        if not include_local and provider not in _STRICT_CLOUD_REQUIRED_PROVIDERS:
            continue
        inventory[provider] = {
            "required_env": _required_env_list_for_provider(provider),
            "optional_env": list(raw.get("optional_env", ())),
            "supports_connectivity_probe": bool(raw.get("supports_connectivity_probe", False)),
        }
    return inventory


def _check_provider_connectivity(
    provider: str,
    config: TeslaFinanceConfig,
    *,
    timeout_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    normalized = normalize_llm_mode(provider)
    configured, configured_via = provider_is_configured(config, normalized)
    checked_at = _utc_now_iso()
    timeout = max(int(timeout_seconds or _provider_connectivity_timeout_seconds()), 1)
    required_env = _required_env_list_for_provider(normalized)

    if normalized == "ollama":
        return {
            "provider": normalized,
            "checked": False,
            "ready": bool(configured and not _is_cloud_mode(config)),
            "configured": bool(configured),
            "configured_via": configured_via or None,
            "missing_env": [],
            "reason": "DISABLED_IN_CLOUD" if _is_cloud_mode(config) else "READY",
            "last_error": "provider_disabled_in_cloud" if _is_cloud_mode(config) else "",
            "checked_at": checked_at,
            "models_detected": [],
        }

    if not configured:
        return {
            "provider": normalized,
            "checked": False,
            "ready": False,
            "configured": False,
            "configured_via": configured_via or None,
            "missing_env": required_env,
            "reason": "MISSING_ENV",
            "last_error": "MISSING_ENV",
            "checked_at": checked_at,
            "models_detected": [],
        }

    api_key = _provider_secret_value(config, normalized)
    base_url = _provider_base_url(config, normalized)

    ok = False
    error = ""
    models: list[str] = []
    if normalized in {"openai", "groq", "deepseek", "mistral"}:
        ok, error, models = _probe_openai_compatible_models(
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout,
        )
    elif normalized == "anthropic":
        ok, error, models = _probe_anthropic_models(
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout,
        )
    elif normalized == "gemini":
        ok, error, models = _probe_gemini_models(
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=timeout,
        )
    else:
        ok = bool(configured)

    return {
        "provider": normalized,
        "checked": True,
        "ready": bool(ok),
        "configured": bool(configured),
        "configured_via": configured_via or None,
        "missing_env": [],
        "reason": "READY" if ok else "AUTH_FAILED",
        "last_error": str(error or "") if ok else str(error or "AUTH_FAILED"),
        "checked_at": checked_at,
        "models_detected": models,
    }


def check_groq_connectivity(
    config: Optional[TeslaFinanceConfig] = None,
    *,
    timeout_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    cfg = config or get_default_config()
    result = _check_provider_connectivity("groq", cfg, timeout_seconds=timeout_seconds)
    return {
        "provider": "groq",
        "checked": bool(result.get("checked", False)),
        "ok": bool(result.get("ready", False)),
        "configured_via": result.get("configured_via"),
        "reason": result.get("reason"),
        "error": str(result.get("last_error", "") or ""),
        "notes": "Groq connectivity check passed." if bool(result.get("ready", False)) else str(result.get("last_error", "")),
        "models": list(result.get("models_detected", [])),
        "checked_at": result.get("checked_at"),
    }


def get_provider_status_map(
    config: Optional[TeslaFinanceConfig] = None,
    *,
    include_connectivity_checks: bool = False,
    providers: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    cfg = config or get_default_config()
    status_map: Dict[str, Dict[str, Any]] = {}
    inventory = get_provider_env_inventory(include_local=True)
    selected_providers = [normalize_llm_mode(item) for item in providers] if providers else list(inventory.keys())

    for provider in selected_providers:
        provider_inventory = inventory.get(provider, {"required_env": [], "optional_env": []})
        required_env = list(provider_inventory.get("required_env", []))
        optional_env = list(provider_inventory.get("optional_env", []))
        default_model_attr = str(_PROVIDER_ENV_REGISTRY.get(provider, {}).get("default_model_attr", "") or "")
        default_model = str(getattr(cfg, default_model_attr, "") or "").strip() or None
        configured, configured_via = provider_is_configured(cfg, provider)

        checked = False
        ready = bool(configured)
        last_error = ""
        reason = "READY" if configured else "MISSING_ENV"
        checked_at = _utc_now_iso()
        models_detected: list[str] = []
        missing_env = [] if configured else required_env

        if provider == "ollama" and _is_cloud_mode(cfg):
            ready = False
            configured = False
            configured_via = "DISABLED_IN_CLOUD"
            reason = "DISABLED_IN_CLOUD"
            last_error = "provider_disabled_in_cloud"
            missing_env = []
        elif include_connectivity_checks:
            if provider == "groq":
                probe = check_groq_connectivity(cfg)
                checked = bool(probe.get("checked", False))
                ready = bool(probe.get("ok", False))
                checked_at = str(probe.get("checked_at", checked_at) or checked_at)
                last_error = str(probe.get("error", "") or "")
                reason = str(probe.get("reason", "") or "") or ("READY" if ready else "AUTH_FAILED")
                models_detected = list(probe.get("models", []))
                if not configured:
                    missing_env = required_env
            else:
                probe = _check_provider_connectivity(provider, cfg)
                checked = bool(probe.get("checked", False))
                ready = bool(probe.get("ready", False))
                last_error = str(probe.get("last_error", "") or "")
                reason = str(probe.get("reason", "") or "") or ("READY" if ready else "AUTH_FAILED")
                checked_at = str(probe.get("checked_at", checked_at) or checked_at)
                models_detected = list(probe.get("models_detected", []))
                missing_env = list(probe.get("missing_env", missing_env))
                configured = bool(probe.get("configured", configured))
                configured_via = str(probe.get("configured_via", configured_via) or configured_via or "") or None

        status_map[provider] = {
            "provider": provider,
            "configured": bool(configured),
            "available": bool(ready),
            "ready": bool(ready),
            "configured_via": configured_via or None,
            "required_env": required_env,
            "optional_env": optional_env,
            "missing_env": missing_env,
            "default_model": default_model,
            "notes": "ready" if ready else "provider_not_ready",
            "models_detected": models_detected,
            "reason": reason,
            "last_error": last_error,
            "checked_at": checked_at,
            "checked": checked,
        }

    return status_map


def load_llm(
    config: Optional[TeslaFinanceConfig] = None,
    mode: Optional[str] = None,
    model_override: Optional[str] = None,
    *,
    strict: bool = False,
) -> LLMInterface:
    """Dynamically load an LLM client from provider mode with optional model override."""
    cfg = config or get_default_config()
    provider = normalize_llm_mode(mode or cfg.llm_model)
    selected_model = (model_override or "").strip()
    raw_mode = (mode or cfg.llm_model or "").strip()
    if not selected_model and provider == "qwen" and _is_likely_local_qwen_model(raw_mode):
        selected_model = raw_mode
    if not selected_model and provider == "ollama" and _is_likely_local_qwen_model(raw_mode):
        selected_model = raw_mode
    cloud_mode = _is_cloud_mode(cfg)

    if provider == "openai":
        from clients.gpt4_client import GPT4TurboClient

        if not cfg.openai_api_key:
            if strict or cloud_mode:
                raise ValueError("OPENAI_API_KEY is required for provider 'openai'")
            from clients.ollama_client import OllamaClient

            logger.warning("OPENAI_API_KEY missing, falling back to Ollama client.")
            return OllamaClient(cfg)
        logger.info("Using OpenAI client")
        return GPT4TurboClient(
            api_key=cfg.openai_api_key,
            model_text=selected_model or getattr(cfg, "model_text", "gpt-5-mini"),
            model_fast=getattr(cfg, "model_fast", "gpt-5-nano"),
            model_vision=getattr(cfg, "model_vision", "gpt-4o-mini"),
            base_url=getattr(cfg, "openai_base_url", None),
            timeout=int(getattr(cfg, "llm_http_timeout", 60)),
        )

    if provider == "groq":
        from clients.gpt4_client import GPT4TurboClient

        if not cfg.groq_api_key:
            if strict or cloud_mode:
                raise ValueError("GROQ_API_KEY is required for provider 'groq'")
            from clients.ollama_client import OllamaClient

            logger.warning("GROQ_API_KEY missing, falling back to Ollama client.")
            return OllamaClient(cfg)
        logger.info("Using Groq client (OpenAI-compatible API)")
        return GPT4TurboClient(
            api_key=cfg.groq_api_key,
            model_text=selected_model or getattr(cfg, "groq_model_text", "llama3-70b-8192"),
            model_fast=getattr(cfg, "groq_model_fast", "mixtral-8x7b-32768"),
            model_vision=getattr(cfg, "groq_model_text", "llama3-70b-8192"),
            base_url=getattr(cfg, "groq_base_url", "https://api.groq.com/openai/v1"),
            timeout=int(getattr(cfg, "llm_http_timeout", 60)),
        )

    if provider == "deepseek":
        from clients.gpt4_client import GPT4TurboClient

        if not cfg.deepseek_api_key:
            if strict or cloud_mode:
                raise ValueError("DEEPSEEK_API_KEY is required for provider 'deepseek'")
            from clients.ollama_client import OllamaClient

            logger.warning("DEEPSEEK_API_KEY missing, falling back to Ollama client.")
            return OllamaClient(cfg)
        logger.info("Using DeepSeek client (OpenAI-compatible API)")
        return GPT4TurboClient(
            api_key=cfg.deepseek_api_key,
            model_text=selected_model or getattr(cfg, "deepseek_model_text", "deepseek-reasoner"),
            model_fast=getattr(cfg, "deepseek_model_fast", "deepseek-chat"),
            model_vision=getattr(cfg, "deepseek_model_text", "deepseek-reasoner"),
            base_url=getattr(cfg, "deepseek_base_url", "https://api.deepseek.com/v1"),
            timeout=int(getattr(cfg, "llm_http_timeout", 60)),
        )

    if provider == "qwen":
        local_qwen_requested = _is_likely_local_qwen_model(raw_mode) or (
            selected_model and _is_likely_local_qwen_model(selected_model)
        )
        if local_qwen_requested:
            if cloud_mode:
                raise ValueError("Local Qwen models via Ollama are disabled in DEPLOYMENT_MODE=cloud")
            from clients.ollama_client import OllamaClient

            logger.info("Using local Qwen model via Ollama (%s)", selected_model or raw_mode)
            runtime_cfg: Any = copy(cfg)
            setattr(runtime_cfg, "ollama_model", selected_model or raw_mode)
            return OllamaClient(runtime_cfg)

        from llm_clients.qwen_client import QwenClient

        if not cfg.qwen_api_key:
            if strict or cloud_mode:
                raise ValueError("QWEN_API_KEY is required for provider 'qwen'")
            from clients.ollama_client import OllamaClient

            logger.warning("QWEN_API_KEY missing, falling back to Ollama client.")
            runtime_cfg: Any = cfg
            fallback_model = selected_model or getattr(cfg, "qwen_model_text", "")
            if fallback_model:
                runtime_cfg = copy(cfg)
                setattr(runtime_cfg, "ollama_model", fallback_model)
            return OllamaClient(runtime_cfg)

        logger.info("Using Qwen client (DashScope compatible API)")
        client = QwenClient(cfg)
        if selected_model:
            client.model_text = selected_model
            client.model_fast = selected_model
        return client

    if provider == "mistral":
        from clients.mistral_client import MistralClient

        if not cfg.mistral_api_key:
            if strict or cloud_mode:
                raise ValueError("MISTRAL_API_KEY is required for provider 'mistral'")
            from clients.ollama_client import OllamaClient

            logger.warning("MISTRAL_API_KEY missing, falling back to Ollama client.")
            return OllamaClient(cfg)
        logger.info("Using Mistral client")
        client = MistralClient(cfg)
        if selected_model:
            client.model_text = selected_model
            client.model_fast = selected_model
        return client

    if provider == "gemini":
        from clients.gemini_client import GeminiClient

        if not cfg.gemini_api_key:
            if strict or cloud_mode:
                raise ValueError("GEMINI_API_KEY is required for provider 'gemini'")
            from clients.ollama_client import OllamaClient

            logger.warning("GEMINI_API_KEY missing, falling back to Ollama client.")
            return OllamaClient(cfg)
        logger.info("Using Gemini client")
        client = GeminiClient(cfg)
        if selected_model:
            client.model_text = selected_model
            client.model_fast = selected_model
            client.model_vision = selected_model
        return client

    if provider == "cohere":
        from clients.cohere_client import CohereClient

        if not cfg.cohere_api_key:
            if strict or cloud_mode:
                raise ValueError("COHERE_API_KEY is required for provider 'cohere'")
            from clients.ollama_client import OllamaClient

            logger.warning("COHERE_API_KEY missing, falling back to Ollama client.")
            return OllamaClient(cfg)
        logger.info("Using Cohere client")
        client = CohereClient(cfg)
        if selected_model:
            client.model = selected_model
        return client

    if provider == "anthropic":
        from clients.anthropic_client import AnthropicClient

        if not cfg.anthropic_api_key:
            if strict or cloud_mode:
                raise ValueError("ANTHROPIC_API_KEY is required for provider 'anthropic'")
            from clients.ollama_client import OllamaClient

            logger.warning("ANTHROPIC_API_KEY missing, falling back to Ollama client.")
            return OllamaClient(cfg)
        logger.info("Using Anthropic client")
        client = AnthropicClient(cfg)
        if selected_model:
            client.model_text = selected_model
            client.model_fast = selected_model
        return client

    if provider == "ollama":
        if cloud_mode:
            raise ValueError("Provider 'ollama' is disabled in DEPLOYMENT_MODE=cloud")
        from clients.ollama_client import OllamaClient

        logger.info("Using Ollama client")
        runtime_cfg: Any = cfg
        if selected_model:
            runtime_cfg = copy(cfg)
            setattr(runtime_cfg, "ollama_model", selected_model)
        return OllamaClient(runtime_cfg)

    if strict or cloud_mode:
        raise ValueError(f"Unknown LLM provider: {provider}")

    from clients.ollama_client import OllamaClient

    logger.warning("Unknown model source '%s', falling back to Ollama.", provider)
    return OllamaClient(cfg)
