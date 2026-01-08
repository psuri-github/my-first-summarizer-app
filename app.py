import gradio as gr
from services import translate_and_summarize

demo = gr.Interface(
    fn=translate_and_summarize,
    inputs=gr.Textbox(lines=10, label="Enter text in Hindi/Spanish/English language"),
    outputs=gr.Textbox(lines=5, label="Summary"),
    title="Multilingual Summarizer (HF Inference API) Translation limited to Hindi and Spanish",
    description="Translates Hindi or Spanish language → English → Summarizes"
)

if __name__ == "__main__":
    demo.launch()
