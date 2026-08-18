from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

prompt1 = PromptTemplate(
    template="Generate   detailed report about {topic}",
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate 5 interesting facts about {report}",
    input_variables=["report"]
)

parser = StrOutputParser()

llm= HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=200,
    temperature=0.7,
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")      
)
model = ChatHuggingFace(llm=llm)

chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({"topic": "cricket"})
print(result)