import os
from huggingface_hub import InferenceClient
from transformers import pipeline
import traceback
import gradio as gr
from langdetect import detect
from functools import lru_cache
import logging
logging.basicConfig(level=logging.INFO)


api_key=os.environ['HUGGINGFACE_API_KEY']


@lru_cache()
def get_translator():
    return pipeline("translation", model="facebook/m2m100_418M", src_lang="auto", tgt_lang="en")

@lru_cache()
def get_summarizer():
   return InferenceClient(token=api_key, model='google/pegasus-xsum')

# Translate any language to English
def translate_to_english(text):
    if not text:
        return ""
    # Load translation model (any language → English)
    translator = get_translator()

    # Hugging Face translation pipeline may have a max length; we truncate long text
    text = text[:4000]
    try:
        src_lang = detect(text)
    except:
        src_lang = "en"
    logging.info("[INFO]input text " + text)
    translated = translator(text, src_lang=src_lang, tgt_lang="en")
    return translated[0]['translation_text']

# Full pipeline: extract → translate → summarize
def translate_and_summarize(input_text):
    try :
        if not input_text:
            return "Please enter some text to summarize."
        logging.info(f"[INFO] Detected input length: {len(input_text)} chars")

        translated_text = translate_to_english(input_text)
        logging.info("[INFO] Translation successful")
        logging.info("[INFO] Translation " + translated_text)
        return summarize_text(translated_text)
    except Exception as e:
        exp_msg = "An unexpected error occurred " + str(e)
        logging.info(exp_msg)
        traceback.print_exc()
        return exp_msg

def summarize_text(text):
    # Fetch Summarizer Inference client
    summarizer = get_summarizer()
    response = summarizer.post(
        json={
            "inputs": text,
            "parameters": {
                "min_length": 30,
                "max_length": 120,
                "do_sample": False
            }
        }
    )
    data = json.loads(response.decode("utf-8"))
    summary = data[0]["summary_text"]
    logging.info("[INFO] Summarization complete")
    return summary

if __name__ == "__main__":
    # Create Gradio interface
    demo = gr.Interface(
        fn=translate_and_summarize,
        inputs="text",
        outputs="text",
        title="Multilingual AI Text Summarizer",
        description="Paste an article or paragraph and get a concise summary."
    )
    demo.launch()
    logging.info("App started successfully")
