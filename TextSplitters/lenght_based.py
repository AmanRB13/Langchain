from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader

loader = PyMuPDFLoader("IPV6-chapter-5.pdf")

documents = loader.load()
print("Number of documents:", len(documents))



splitter = CharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
    separator=''
)

result = splitter.split_documents(documents)

print(result[0].page_content)