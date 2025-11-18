import os
from huggingface_hub import InferenceClient

API_KEY = os.getenv("HUGGINGFACE_API_KEY")
if not API_KEY:
    raise RuntimeError("HUGGINGFACE_API_KEY environment variable is missing!")

# Remote translation model
translation_client = InferenceClient(
    model="google-t5/t5-base",
    token=API_KEY
)

# Remote summarization model
summarizer_client = InferenceClient(
    model="google/pegasus-xsum",
    token=API_KEY
)
