import requests
import json
import logging
from langdetect import detect
from config import translation_client, summarizer_client, API_KEY

# -------------------------------------------------
# Logging Setup
# -------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,               # Change to INFO in production
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

LANG_MAP = {
    "hi": "hin",
    "fr": "fra",
    "de": "deu",
    "es": "spa",
    "zh": "zho",
    "ar": "arb",
    "pt": "por",
    "ru": "rus",
    "ta": "tam",
}

# -------------------------------------------------
# Remote Translation
# -------------------------------------------------

API_URL = "https://api-inference.huggingface.co/models/Helsinki-NLP/opus-mt-mul-en"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}

def translate_to_english(text: str) -> str:
    if not text.strip():
        logger.debug("translate_to_english: empty text received")
        return ""

    try:
        src_lang = detect(text)
    except Exception as e:
        src_lang = "en"
        logger.warning(f"Language detection failed, defaulting to 'en'. Error: {e}")
        return text

    if src_lang == "en":
        return text

    # human-readable or language name mapping
    TRANSLATION_LANG_MAP = {
        "hi": "Hindi",
        "ta": "Tamil",
        "fr": "French",
        "de": "German",
        "es": "Spanish",
        "zh": "Chinese",
        "ar": "Arabic",
        # add more as needed
    }
    lang_name = TRANSLATION_LANG_MAP.get(src_lang, src_lang)

    if not lang_name:
        logger.warning(f"Unsupported language: {src_lang}")
        return text
    # Prompt-based translation
    prompt = f"translate {lang_name} to English: {text}"

    # Use text_generation() for NLLB
    result = translation_client.text_generation(
        prompt,
        model="facebook/nllb-200-distilled-600M",
        max_new_tokens=512,
        do_sample=False,
        temperature=0.0,
        return_full_text=False
    )

    return result.strip()

# -------------------------------------------------
# Remote Summarization
# -------------------------------------------------
def summarize_text(text: str) -> str:
    if not text.strip():
        logger.debug("summarize_text: empty text received")
        return ""

    MAX_CHARS = 3500
    if len(text) > MAX_CHARS:
        logger.warning("Input text too long, truncating for summarization")
        text = text[:MAX_CHARS]

    logger.debug(f"Summarizing text (first 200 chars): {text[:200]}...")

    try:
        response = summarizer_client.summarization(text)
        logger.debug(f"Summarizer raw output: {response}")
        return response["summary_text"]
    except Exception as e:
        logger.error("Summarization failed", exc_info=True)
        return f"Error: {e}"

# -------------------------------------------------
# Main pipeline
# -------------------------------------------------
def translate_and_summarize(text: str) -> str:
    logger.debug("Starting translate_and_summarize workflow")
    if not text:
        return "Please enter some text."

    try:
        translated = translate_to_english(text)
        logger.debug(f"Translated Text: {translated}")

        summary = summarize_text(translated)
        logger.debug(f"Final Summary: {summary}")

        return summary

    except Exception as e:
        logger.error(f"Unexpected pipeline error: {e}", exc_info=True)
        return f"An unexpected error occurred: {str(e)}"
