import os
from huggingface_hub import InferenceClient

API_KEY = os.getenv("HUGGINGFACE_API_KEY")
if not API_KEY:
    raise RuntimeError("HUGGINGFACE_API_KEY environment variable is missing!")

# Remote translation model
translation_client = InferenceClient(
    model="facebook/nllb-200-distilled-600M",
    token=API_KEY
)

# Remote summarization model
summarizer_client = InferenceClient(
    model="facebook/bart-large-cnn",
    token=API_KEY
)
