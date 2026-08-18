# used to retrieve query that are not only relevalent to query but also are diverse from each otherss 

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma


emedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"     )

docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]

vector_store = Chroma.from_documents(
    documents=docs,
    embedding=emedding,

)

retreiver = vector_store.as_retriever(
    search_type="mmr",
    kwargs={
        "k": 3,
        "lambda_mult": 0.5,  # 1 means less diversity, 0 means more diversity
    }
)


results = retreiver.invoke('"What is langchain?')
for i, document in enumerate(results):
    print(f"\nDocument {i + 1}")
    print(f"Content: {document.page_content}")

