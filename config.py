import os
from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

load_dotenv()

model = LiteLlm(
    model="openai/wnofibsjlomanbprgbdp",
    api_base="https://api.lehmus-ai.oulu.fi/v1",
    api_key=os.environ.get("LEHMUS_API_KEY"),
)