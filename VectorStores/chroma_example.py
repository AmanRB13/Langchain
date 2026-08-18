from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma


embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


documents = [
    Document(
        page_content="Python is a popular programming language.",
        metadata={"category": "programming", "difficulty": "easy"}
    ),

    Document(
        page_content="Java is an object-oriented programming language.",
        metadata={"category": "programming", "difficulty": "medium"}
    ),

    Document(
        page_content="ChromaDB is a vector database used to store embeddings.",
        metadata={"category": "database", "difficulty": "easy"}
    ),

    Document(
        page_content="FAISS is a library for efficient similarity search.",
        metadata={"category": "database", "difficulty": "medium"}
    ),

    Document(
        page_content="Machine learning allows computers to learn patterns from data.",
        metadata={"category": "machine-learning", "difficulty": "medium"}
    ),

    Document(
        page_content="Deep learning uses neural networks with multiple layers.",
        metadata={"category": "machine-learning", "difficulty": "hard"}
    ),
]


vector_stores = Chroma.from_documents(
    documents=documents,
    embedding=embedding,
    persist_directory="./chroma_db",
    collection_name='my_collection',

)


query = 'What is used as a vector database?'

results =vector_stores.similarity_search(query,k=2) # results is a list of Document objects 


for result in results:
    print(result.page_content)

results1= vector_stores.similarity_search_with_score(query,k=3)

for i, (document, score) in enumerate(results1):
    print(f"\nDocument {i+1}")
    print("Score:", score)
    print("Content:", document.page_content)

# ADD the new documents 


new_document = Document(
    page_content="TensorFlow is a framework used for machine learning.",
    metadata={
        "category": "machine-learning",
        "difficulty": "medium"
    }
)

vector_stores.add_documents(
    [new_document],
    ids=["doc_7"]
)

print("New document added to the vector store.")


# Get the Chroma collection

collection = vector_stores._collection

data = collection.get()

print("Number of documents:", len(data["ids"]))


# Show all documents

print("\n--- All Documents ---")

for i in range(len(data["ids"])):
    print(f"\nID: {data['ids'][i]}")
    print(f"Document: {data['documents'][i]}")
    print(f"Metadata: {data['metadatas'][i]}")


# Similarity search after adding the new document

results = vector_stores.similarity_search(
    "machine learning frameworks",
    k=3
)

print("\n--- Similarity Search ---")

for result in results:
    print(result.page_content)


# DELETE the document

vector_stores.delete(["doc_7"])

print('\nDocument with ID "doc_7" deleted from the vector store.')


# Get collection again

data = collection.get()

print("Number of documents after deletion:", len(data["ids"]))