import json
import logging
from langdetect import detect
from config import translation_client, summarizer_client

# -------------------------------------------------
# Logging Setup
# -------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,               # Change to INFO in production
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# -------------------------------------------------
# Remote Translation
# -------------------------------------------------
def translate_to_english(text: str) -> str:
    if not text:
        logger.debug("translate_to_english: empty text received")
        return ""

    # detect source lang
    try:
        src_lang = detect(text)
        logger.debug(f"Detected language: {src_lang}")
    except Exception as e:
        src_lang = "en"
        logger.warning(f"Language detection failed, defaulting to 'en'. Error: {e}")

    prompt = f"Translate this from {src_lang} to English:\n{text}"
    logger.debug(f"Translation prompt: {prompt}")

    try:
        output = translation_client.text_generation(
            prompt=prompt,
            max_new_tokens=200,
            temperature=0.3
        )
        logger.debug(f"Translation API raw output: {output}")
        return output

    except Exception as e:
        logger.error(f"Translation failed: {e}", exc_info=True)
        return f"Error: {e}"


# -------------------------------------------------
# Remote Summarization
# -------------------------------------------------
def summarize_text(text: str) -> str:
    logger.debug(f"Summarizing text: {text[:200]}...")
    try:
        response = summarizer_client.text_generation(  # ← using text_generation for consistency
            prompt=text,
            max_new_tokens=80,
            temperature=0.1
        )
        logger.debug(f"Summarizer raw output: {response}")
        return response

    except Exception as e:
        logger.error(f"Summarization failed: {e}", exc_info=True)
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
