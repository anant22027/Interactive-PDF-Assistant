"""
Run this once to see which models your API key can actually use:
    python list_models.py

It prints every model available to your key, and which ones support
embedContent (needed for get_vector_store/user_input) and
generateContent (needed for the chat/answer step).
"""
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

print("Models available to your API key:\n")
for m in genai.list_models():
    print(f"- {m.name}")
    print(f"    supported methods: {m.supported_generation_methods}")