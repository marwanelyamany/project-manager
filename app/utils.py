import os
import re
from typing import Any

from langchain.chat_models import init_chat_model

try:
    from langchain_community.llms import LlamaCpp
except ImportError:
    LlamaCpp = None


def safe_load_env() -> None:
    from dotenv import load_dotenv

    root = os.path.dirname(os.path.dirname(__file__))
    env_path = os.path.join(root, ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)


def build_llm(model_choice: str, config: Any):
    model_choice = model_choice.lower()
    if model_choice == "openrouter":
        if not config.openrouter_api_key:
            raise ValueError(
                "OPENROUTER_API_KEY must be set for OpenRouter model use."
            )
        return init_chat_model(
            model="openai/gpt-4o-mini",  # Default OpenRouter model
            model_provider="openrouter",
            api_key=config.openrouter_api_key,
            base_url=config.openrouter_api_base,
            temperature=config.default_temperature,
            max_tokens=config.default_max_tokens,
        )

    if model_choice == "groq":
        if not config.groq_api_key:
            raise ValueError("GROQ_API_KEY must be set for Groq model use.")
        try:
            return init_chat_model(
                model="llama-3.1-8b-instant",
                model_provider="groq",
                api_key=config.groq_api_key,
                temperature=config.default_temperature,
                max_tokens=config.default_max_tokens,
            )
        except ImportError as exc:
            raise ImportError(
                "Failed to initialize Groq chat model. Install `langchain-groq` and ensure the package is available." 
            ) from exc

    if model_choice == "llama":
        if LlamaCpp is None:
            raise ImportError(
                "LlamaCpp is unavailable. Install llama-cpp-python after enabling Windows long path support, "
                "or use OpenRouter models instead."
            )
        if not config.llama_model_path:
            raise ValueError("LLAMA_MODEL_PATH must be set for llama model choice.")
        return LlamaCpp(
            model_path=config.llama_model_path,
            temperature=config.default_temperature,
            max_tokens=config.default_max_tokens,
        )

    raise ValueError(f"Unsupported model choice: {model_choice}")


def normalize_tasks(raw_text: str) -> list[dict[str, str]]:
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    tasks = []
    for idx, line in enumerate(lines, start=1):
        text = re.sub(r'^\s*(?:\d+\s*[\.)\-:]|[-*])\s*', '', line)
        if not text:
            continue
        tasks.append({"id": str(idx), "description": text})
    return tasks


def render_gantt_markdown(tasks: list[dict[str, str]]) -> str:
    output = ["### Gantt-Style Timeline", "", "| Task | Estimate | Priority | Timeline |", "|---|---|---|---|"]
    for task in tasks:
        output.append(
            f"| {task['description']} | {task['estimate']} | {task['priority']} | {task.get('timeline','TBD')} |"
        )
    return "\n".join(output)
