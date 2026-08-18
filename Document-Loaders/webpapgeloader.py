from langchain_community.document_loaders import WebBaseLoader
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template = 'Answer me the question:{question} from text: {text}\n',
    input_variables = ['text','question']
)

parser = StrOutputParser()



url = 'https://www.daraz.pk/products/apple-macbook-air-mly33-mid-night-m2-chip-8-core-cpu-8gb-256gb-ssd-136-i364571578.html'
loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | model | parser
result = chain.invoke({"text": docs[0].page_content,"question":"What is this about ?"})
print(result)