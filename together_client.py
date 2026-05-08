import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from openai import DefaultHttpxClient, OpenAI


load_dotenv(Path(__file__).with_name(".env"))


DEFAULT_MODEL = os.getenv("TOGETHER_MODEL", "meta-llama/Llama-3.2-3B-Instruct-Turbo")


def get_proxy_url() -> str:
    return os.environ.get("TOGETHER_BASE_URL", "https://api.together.xyz/")


def get_proxy_headers() -> dict:
    return {"Authorization": os.environ.get("TOGETHER_API_KEY", "")}


def create_client() -> OpenAI:
    together_api_key = os.getenv("TOGETHER_API_KEY")
    if not together_api_key:
        raise RuntimeError(
            "Missing TOGETHER_API_KEY. Add it to your environment or ai-agents/.env."
        )

    base_url = get_proxy_url().rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    transport = httpx.HTTPTransport(verify=False)
    http_client = DefaultHttpxClient(
        transport=transport,
        headers=get_proxy_headers(),
    )

    return OpenAI(
        api_key=together_api_key,
        base_url=base_url,
        http_client=http_client,
    )
