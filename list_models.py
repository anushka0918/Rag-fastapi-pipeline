import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

with open("models.txt", "w") as f:
    try:
        f.write("Available Gemini Models:\n")
        for model in client.models.list():
            if "gemini" in model.name:
                f.write(f"- {model.name}\n")
    except Exception as e:
        f.write(f"Error listing models: {e}\n")
