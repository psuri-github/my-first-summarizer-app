import logging
from langdetect import detect
from transformers import pipeline
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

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

# -------------------------------------------------
# Translation that should work
# -------------------------------------------------


def translate_to_english(text: str) -> str:
    if not text.strip():
        logger.debug("translate_to_english: empty text received")
        return ""

    try:
        src_lang = detect(text)
        logger.debug(f"Detected language: {src_lang}")
    except Exception:
        src_lang = "en"
        logger.warning(
            f"Language detection failed, defaulting to 'en'. Error: {e}")
        return "Language Detection Failed!!!!!"

    if src_lang.lower() == "en":
        return text

    try:
        translation_model = "Helsinki-NLP/opus-mt-hi-en"
        match src_lang.lower():
            case "hi":
                translation_model = "Helsinki-NLP/opus-mt-hi-en"
                logger.debug("Translating Hindi text to English")
            case "es":
                translation_model = "Helsinki-NLP/opus-mt-es-en"
                logger.debug("Translating Spanish text to English")
            case _:
                logger.debug("Unsupported Language Expect Garbage Translation")
        tokenizer = AutoTokenizer.from_pretrained(translation_model)
        translation_model = AutoModelForSeq2SeqLM.from_pretrained(
            translation_model)
        # Perform the actual translation
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512)
        output_tokens = translation_model.generate(**inputs)
        translated_text = tokenizer.decode(
            output_tokens[0], skip_special_tokens=True)
        return translated_text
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
