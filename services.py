import requests
import json
import logging
from langdetect import detect
from config import translation_client, summarizer_client, API_KEY
from transformers import pipeline

# Load summarization pipeline
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")


# -------------------------------------------------
# Logging Setup
# -------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,               # Change to INFO in production
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Map langdetect codes to NLLB codes if needed
LANG_MAP = {
    "hi": "hin_Latn",  # Hindi
    "ta": "tam_Latn",  # Tamil
    "fr": "fra_Latn",
    "de": "deu_Latn",
    # ... add others you need
}

# -------------------------------------------------
# Remote Translation
# -------------------------------------------------

HEADERS = {"Authorization": f"Bearer {API_KEY}"}

def translate_to_english(text: str) -> str:
    if not text.strip():
        logger.debug("translate_to_english: empty text received")
        return ""

    try:
        src_lang = detect(text)
        logger.debug(f"Detected language: {src_lang}")
    except Exception:
        src_lang = "en"
        logger.warning(f"Language detection failed, defaulting to 'en'. Error: {e}")
        return "Language Detection Failed!!!!!"

    if src_lang.lower() == "en":
        return text

    try:
        result = translation_client.translation(
            text,
            model="Helsinki-NLP/opus-mt-mul-en",
            src_lang=src_lang,
            tgt_lang="en"
        )
        return result["translation_text"]
    except Exception as e:
        logger.error(f"Translation failed: {e}", exc_info=True)
        return "TRANSLATION FAILED!!!!"

# -------------------------------------------------
# Summarization that works
# -------------------------------------------------
def summarize_text(text: str) -> str:
    summary = summarizer(text)
    return summary[0]['summary_text']

# -------------------------------------------------
# Remote Summarization
# -------------------------------------------------
def summarize_remote_text(text: str) -> str:
    if not text.strip():
        logger.debug("summarize_text: empty text received")
        return ""

    MAX_CHARS = 3500
    if len(text) > MAX_CHARS:
        logger.warning("Input text too long, truncating for summarization")
        text = text[:MAX_CHARS]

    logger.debug(f"Summarizing text (first 200 chars): {text[:200]}...")

    try:
        response = summarizer_client.summarization(
            text,
            model="facebook/bart-large-cnn"
        )
        summary_text = response["summary_text"]
        logger.debug(f"Summary: {summary_text[:100]}...")
        return summary_text
    except Exception as e:
        logger.error(f"Summarization failed: {e}", exc_info=True)
        return text  # fallback to original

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
