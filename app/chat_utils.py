import google.generativeai as genai
from app.config import API_KEY

def get_chat_model():
    if not API_KEY:
        raise RuntimeError("API_KEY is missing in config.py")

    genai.configure(api_key=API_KEY)

    model = genai.GenerativeModel(
        model_name="models/gemini-2.5-flash",
        generation_config={
            "temperature": 0.0,
            "max_output_tokens": 512
        }
    )
    return model

def ask_chat_model(chat_model, question: str):
    response = chat_model.generate_content(question)
    return response.text
