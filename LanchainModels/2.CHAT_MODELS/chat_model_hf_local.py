import os

# Store Hugging Face models on D drive
os.environ["HF_HOME"] = "D:/huggingface"

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.1,
        "max_new_tokens": 100,
    },
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of nepal?")

print(result.content)