import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def setting(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def required_setting(name: str) -> str:
    value = setting(name).strip()
    if not value or value.startswith("replace-with-"):
        raise ValueError(f"Missing required setting: {name}")
    return value


def model_provider() -> str:
    provider = setting("LLM_PROVIDER", "openai").lower()
    if provider not in {"openai", "ollama"}:
        raise ValueError(
            "LLM_PROVIDER must be 'openai' or 'ollama'"
        )
    return provider
