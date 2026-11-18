"""Hybrid Cloud + Workstation Open-Weights + Jetson Edge Model Router.

Provides unified LangChain BaseChatModel instantiation for:
- Cloud Frontier APIs:
  - Google Gemini (`google_genai`): Gemini Robotics ER 2, Gemini 4 Carbon, Gemini 3.8 Flash
  - Anthropic Claude (`anthropic`): Claude Opus 5.5, Claude Sonnet 5.5, Claude Fable 5.2
  - OpenAI GPT (`openai`): GPT-6.2 Astra, GPT-6.2 Sol, GPT-4o
- Workstation / DGX Open-Weights via vLLM / SGLang (`openai_compatible`):
  Qwen3.8-VL / Qwen3.8-Flash-Next, DeepSeek V4-Pro, GLM-5.3, Kimi K3, Llama 4 Scout
- On-Robot Jetson AGX Orin / Orin NX / Thor via Ollama / TensorRT-LLM (`openai_compatible`):
  Gemma 4 26B-A4B (3.8B active MoE) & Gemma 4 E4B
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI


DEFAULT_MODELS_CONFIG = Path(__file__).resolve().parents[3] / "config" / "models.yaml"


@dataclass(frozen=True)
class ModelEndpointSpec:
    key: str
    provider: str
    model: str
    base_url: str | None
    api_key: str
    temperature: float
    max_tokens: int
    capabilities: list[str]
    notes: str = ""


class HybridModelRouter:
    """Resolves role-based LLM/VLM models across cloud, workstation GPU, and Jetson edge."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        path = Path(config_path) if config_path else DEFAULT_MODELS_CONFIG
        with path.open("r", encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f)

    def list_specs(self) -> dict[str, ModelEndpointSpec]:
        specs: dict[str, ModelEndpointSpec] = {}
        for key, raw in self.cfg.get("providers", {}).items():
            base_url_env = raw.get("base_url_env")
            base_url = (
                os.environ.get(base_url_env, raw.get("default_base_url"))
                if base_url_env
                else raw.get("default_base_url")
            )
            api_key_env = raw.get("api_key_env", "")
            api_key = os.environ.get(api_key_env, "")
            if not api_key and raw["provider"] == "google_genai":
                api_key = os.environ.get("GOOGLE_API_KEY", "")
            if not api_key and raw["provider"] == "openai_compatible":
                api_key = "local-open-weights"

            specs[key] = ModelEndpointSpec(
                key=key,
                provider=raw["provider"],
                model=raw["model"],
                base_url=base_url,
                api_key=api_key,
                temperature=float(raw.get("temperature", 0.1)),
                max_tokens=int(raw.get("max_tokens", 2048)),
                capabilities=list(raw.get("capabilities", [])),
                notes=str(raw.get("notes", "")),
            )
        return specs

    def resolve_role_candidates(self, role: str) -> list[ModelEndpointSpec]:
        roles = self.cfg.get("role_assignments", {})
        if role not in roles:
            raise KeyError(f"Unknown model role '{role}'. Available roles: {sorted(roles.keys())}")
        entry = roles[role]
        specs = self.list_specs()
        ordered_keys = [entry["primary"], *entry.get("fallbacks", [])]
        return [specs[k] for k in ordered_keys if k in specs]

    def build_chat_model(self, model_key: str) -> BaseChatModel:
        specs = self.list_specs()
        if model_key not in specs:
            raise KeyError(f"Unknown model_key '{model_key}'. Available: {sorted(specs.keys())}")
        spec = specs[model_key]

        if spec.provider == "google_genai":
            return ChatGoogleGenerativeAI(
                model=spec.model,
                google_api_key=spec.api_key or "missing-gemini-key",
                temperature=spec.temperature,
                max_output_tokens=spec.max_tokens,
            )

        if spec.provider == "anthropic":
            return ChatAnthropic(
                model_name=spec.model,
                api_key=spec.api_key or "missing-anthropic-key",
                temperature=spec.temperature,
                max_tokens_to_sample=spec.max_tokens,
            )

        if spec.provider in ("openai", "openai_compatible"):
            kwargs: dict[str, Any] = {
                "model": spec.model,
                "api_key": spec.api_key or "missing-openai-key",
                "temperature": spec.temperature,
                "max_tokens": spec.max_tokens,
            }
            if spec.base_url:
                kwargs["base_url"] = spec.base_url
            return ChatOpenAI(**kwargs)

        raise ValueError(f"Unsupported provider type '{spec.provider}' for '{model_key}'")

    def probe_local_endpoint(self, spec: ModelEndpointSpec, timeout_s: float = 0.8) -> bool:
        """Fast availability probe for Cloud API keys and local vLLM / SGLang / Ollama servers."""
        if spec.provider == "google_genai":
            return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        if spec.provider == "anthropic":
            return bool(os.environ.get("ANTHROPIC_API_KEY"))
        if spec.provider == "openai" and not spec.base_url:
            return bool(os.environ.get("OPENAI_API_KEY"))
        if not spec.base_url:
            return False
        try:
            resp = httpx.get(f"{spec.base_url.rstrip('/')}/models", timeout=timeout_s)
            return resp.status_code < 500
        except Exception:
            return False

    def select_live_model_for_role(self, role: str) -> tuple[ModelEndpointSpec, BaseChatModel] | None:
        """Return the first reachable cloud, workstation, or Jetson edge model for `role`."""
        for spec in self.resolve_role_candidates(role):
            if self.probe_local_endpoint(spec):
                return spec, self.build_chat_model(spec.key)
        return None
