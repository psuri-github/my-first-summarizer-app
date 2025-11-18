import json
from langdetect import detect
from config import translation_client, summarizer_client

# ---------------------------
# Remote Translation
# ---------------------------
def translate_to_english(text: str) -> str:
    if not text:
        return ""

    # detect source lang
    try:
        src_lang = detect(text)
    except:
        src_lang = "en"

    # M2M100 needs a prompt-based translation instruction
    prompt = f"Translate this from {src_lang} to English:\n{text}"

    try:
        output = translation_client.text_generation(
            prompt=prompt,
            max_new_tokens=200,
            temperature=0.3
        )
        return output
    except Exception as e:
        return f"Error: {e}"

# ---------------------------
# Remote Summarization
# ---------------------------
def summarize_text(text: str) -> str:
    response = summarizer_client.summarization(text)
    return response["summary_text"]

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
