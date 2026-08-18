from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableParallel,RunnableSequence

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template = 'Prepare a summary of the following text:\n{text}\nSummary:',
    input_variables = ['text']
)

parser = StrOutputParser()

loader = TextLoader("example.txt")

docs = loader.load()

print(docs)
print(type(docs))
print(len(docs))
print(docs[0].page_content)


chain = prompt | model | parser

result = chain.invoke({"text": docs[0].page_content})
print(result)
