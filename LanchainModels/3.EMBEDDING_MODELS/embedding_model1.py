from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

embedding = OpenAIEmbeddings(model="text-embedding-3-large",dimensions = 32)
documents = [
    'The quick brown fox jumps over the lazy dog.',
    'I love programming in Python.',
     'LangChain is a powerful framework for building applications with LLMs.',   
]

result=embedding.embed_documents(documents)
print(str(result))

