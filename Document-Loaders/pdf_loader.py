from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("IPV6-chapter-4.pdf")

docs = loader.load()

print(docs[0].page_content)
print(len(docs))