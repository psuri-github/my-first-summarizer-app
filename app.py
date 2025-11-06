from transformers import pipeline
import gradio as gr

# Load translation model (any language → English)
translator = pipeline("translation", model="facebook/m2m100_418M", src_lang="auto", tgt_lang="en")

# Load pretrained model
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# Translate any language to English
def translate_to_english(text):
    if not text:
        return ""
    # Hugging Face translation pipeline may have a max length; we truncate long text
    text = text[:4000]
    translated = translator(text)
    return translated[0]['translation_text']

# Full pipeline: extract → translate → summarize
def translate_and_summarize(file_obj):
    text = extract_text(file_obj)
    if not text:
        return "No readable text found in the file."
    
    translated_text = translate_to_english(text)
    summary = summarizer(translated_text, max_length=150, min_length=40, do_sample=False)
    return summary[0]['summary_text']

def summarize_text(text):
    summary = summarizer(text, max_length=100, min_length=25, do_sample=False)
    return summary[0]['summary_text']

# Create Gradio interface
demo = gr.Interface(
    fn=translate_and_summarize,
    inputs="text",
    outputs="text",
    title="Multilingual AI Text Summarizer",
    description="Paste an article or paragraph and get a concise summary."
)

if __name__ == "__main__":
    demo.launch()
