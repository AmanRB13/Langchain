from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

template2 = PromptTemplate(
    template="Summarize the following text in five sentences: {text}",
    input_variables=["text"]
)

prompt1 = template1.invoke({
    "topic": "The impact of climate change on global agriculture."
})

result1 = model.invoke(prompt1)

prompt2 = template2.invoke({
    "text": result1.content
})

result2 = model.invoke(prompt2)

print(result2.content)