import os
from huggingface_hub import InferenceClient
from huggingface_hub import model_info

API_KEY = os.getenv("HUGGINGFACE_API_KEY")
if not API_KEY:
    raise RuntimeError("HUGGINGFACE_API_KEY environment variable is missing!")

# Remote translation model
# Clients
translation_client = InferenceClient()   # For translation
summarizer_client = InferenceClient()    # For summarization

#translation_client = InferenceClient(
#    model="facebook/nllb-200-distilled-600M",
#    token=API_KEY
#)

# Remote summarization model
#summarizer_client = InferenceClient(
#    model="facebook/bart-large-cnn",
#    token=API_KEY
#)

client = InferenceClient()
translation_info = model_info("facebook/nllb-200-distilled-600M")
print("Translation Tasks")
print(translation_info.pipeline_tag)
print(translation_info.tags)
summarizer_info = model_info("facebook/bart-large-cnn")
print("Summarizer Tasks")
print(summarizer_info.pipeline_tag)  # see supported tasks
print(summarizer_info.tags)  # see supported tasks
