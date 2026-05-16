"""Project-wide configuration: paths, models, env-loaded secrets."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
SESSIONS_DIR: Path = PROJECT_ROOT / "sessions"
DATA_DIR.mkdir(exist_ok=True)
SESSIONS_DIR.mkdir(exist_ok=True)

DATASET_NAME: str = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

NEBIUS_API_KEY: str = os.environ.get("NEBIUS_API_KEY", "")
NEBIUS_BASE_URL: str = os.environ.get("NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1/")

ROUTER_MODEL: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
AGENT_MODEL: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
PROFILE_MODEL: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"

MAX_ITERATIONS: int = 12
