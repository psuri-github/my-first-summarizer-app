import json
from langdetect import detect
from config import translation_client, summarizer_client

# ---------------------------
# Remote Translation
# ---------------------------
def translate_to_english(text: str) -> str:
    if not text:
        return ""

    try:
        src_lang = detect(text)
    except:
        src_lang = "en"

    payload = {
        "inputs": text,
        "parameters": {
            "src_lang": src_lang,
            "tgt_lang": "en"
        }
    }

    response = translation_client(**payload)
    return response[0]["translation_text"]

# ---------------------------
# Remote Summarization
# ---------------------------
def summarize_text(text: str) -> str:
    payload = {
        "inputs": text,
        "parameters": {
            "min_length": 30,
            "max_length": 120,
            "do_sample": False
        }
    }

    response = summarizer_client(**payload)
    return response[0]["summary_text"]

# ---------------------------
# Main pipeline
# ---------------------------
def translate_and_summarize(text: str) -> str:
    if not text:
        return "Please enter some text."

    try:
        translated = translate_to_english(text)
        summary = summarize_text(translated)
        return summary

    except Exception as e:
        return f"An unexpected error occurred: {str(e)}"
