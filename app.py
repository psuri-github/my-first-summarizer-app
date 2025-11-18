import gradio as gr
from services import translate_and_summarize

demo = gr.Interface(
    fn=translate_and_summarize,
    inputs=gr.Textbox(lines=10, label="Enter text in ANY language"),
    outputs=gr.Textbox(lines=5, label="Summary"),
    title="Multilingual Summarizer (HF Inference API)",
    description="Translates any language → English → Summarizes using Pegasus. Fully remote via Hugging Face Inference API."
)

if __name__ == "__main__":
    demo.launch()
