"""One interface to the language model, whichever provider runs it."""
import json

from meridian.config import model_provider, required_setting, setting


class ModelError(RuntimeError):
    """The model could not be reached or did not return usable JSON."""


def ask_openai(model: str, system: str, user: str, schema: dict) -> str:
    from openai import OpenAI

    client = OpenAI(
        api_key=required_setting("OPENAI_API_KEY"),
        timeout=60.0,
        max_retries=0,
    )
    response = client.responses.create(
        model=model,
        instructions=system,
        input=user,
        text={"format": {
            "type": "json_schema",
            "name": "result",
            "schema": schema,
            "strict": True,
        }},
    )
    return response.output_text


def ask_ollama(model: str, system: str, user: str, schema: dict) -> str:
    from ollama import Client

    client = Client(
        host=setting("OLLAMA_HOST", "http://localhost:11434")
    )
    response = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        format=schema,
        options={"temperature": 0},
    )
    return response.message.content


def complete_json(system: str, user: str, schema: dict) -> dict:
    """Ask the configured model for JSON that follows the schema."""
    provider = model_provider()
    model = required_setting("LLM_MODEL")
    ask = ask_openai if provider == "openai" else ask_ollama
    try:
        return json.loads(ask(model, system, user, schema))
    except Exception as error:
        raise ModelError(
            f"{provider}: {type(error).__name__}: {error}"[:300]
        ) from error
