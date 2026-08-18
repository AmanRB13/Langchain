from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma


# --------------------------------
# 1. Embedding model
# --------------------------------

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------
# 2. Documents
# --------------------------------

documents = [
    Document(
        page_content="Python is a popular programming language."
    ),

    Document(
        page_content="Java is an object-oriented programming language."
    ),

    Document(
        page_content="ChromaDB is a vector database used to store embeddings."
    ),

    Document(
        page_content="FAISS is a library for efficient similarity search."
    ),

    Document(
        page_content="Machine learning allows computers to learn patterns from data."
    ),

    Document(
        page_content="Deep learning uses neural networks with multiple layers."
    ),
]


# --------------------------------
# 3. Create Vector Store
# --------------------------------

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding,
    collection_name="retriever_demo",
    persist_directory="./chroma_db"
)


# --------------------------------
# 4. Convert Vector Store
#    into a Retriever
# --------------------------------

retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)


# --------------------------------
# 5. Search using Retriever
# --------------------------------

query = "What is a vector database?"

results = retriever.invoke(query)


# --------------------------------
# 6. Print results
# --------------------------------

for i, document in enumerate(results):

    print(f"\nDocument {i + 1}")
    print("Content:", document.page_content)