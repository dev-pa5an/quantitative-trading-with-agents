import os
from pathlib import Path
from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

load_dotenv(Path(__file__).resolve().parent / ".env")

model = LiteLlm(
    model=os.environ.get("MODEL"),
    api_base=os.environ.get("API_BASE_URL"),
    api_key=os.environ.get("LEHMUS_API_KEY"),
)