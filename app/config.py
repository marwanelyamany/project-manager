import os
from dataclasses import dataclass, field
from dotenv import load_dotenv


def safe_load_env() -> None:
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)


def _env_or_none(*keys: str) -> str | None:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return None


@dataclass
class AppConfig:
    openrouter_api_key: str | None = field(default_factory=lambda: _env_or_none("OPENROUTER_API_KEY", "OPENAI_API_KEY"))
    openrouter_api_base: str | None = field(default_factory=lambda: os.environ.get("OPENROUTER_API_BASE") or "https://openrouter.ai/api/v1")
    groq_api_key: str | None = field(default_factory=lambda: _env_or_none("GROQ_API_KEY"))
    llama_model_path: str | None = field(default_factory=lambda: _env_or_none("LLAMA_MODEL_PATH"))
    default_temperature: float = 0.2
    default_max_tokens: int = 512
    default_task_limit: int = 10
