import os
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import (
    HuggingFaceEmbeddings,
    HuggingFaceEndpoint,
    ChatHuggingFace
)
from langchain_classic.retrievers import MultiQueryRetriever

# ============================================================
# Load environment variables from .env
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=0.1,
    max_new_tokens=256
)

chat_model = ChatHuggingFace(llm=llm)


# ============================================================
# Embedding model
# ============================================================

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ============================================================
# Documents
# ============================================================

all_docs = [
    Document(
        page_content="Regular walking boosts heart health and can reduce symptoms of depression.",
        metadata={"source": "H1"}
    ),

    Document(
        page_content="Consuming leafy greens and fruits helps detox the body and improve longevity.",
        metadata={"source": "H2"}
    ),

    Document(
        page_content="Deep sleep is crucial for cellular repair and emotional regulation.",
        metadata={"source": "H3"}
    ),

    Document(
        page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity.",
        metadata={"source": "H4"}
    ),

    Document(
        page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy.",
        metadata={"source": "H5"}
    ),

    Document(
        page_content="The solar energy system in modern homes helps balance electricity demand.",
        metadata={"source": "I1"}
    ),

    Document(
        page_content="Python balances readability with power, making it a popular system design language.",
        metadata={"source": "I2"}
    ),

    Document(
        page_content="Photosynthesis enables plants to produce energy by converting sunlight.",
        metadata={"source": "I3"}
    ),

    Document(
        page_content="The 2022 FIFA World Cup was held in Qatar and drew global energy and excitement.",
        metadata={"source": "I4"}
    ),

    Document(
        page_content="Black holes bend spacetime and store immense gravitational energy.",
        metadata={"source": "I5"}
    ),
]


# ============================================================
# Create Chroma Vector Store
# ============================================================

vector_store = Chroma.from_documents(
    documents=all_docs,
    embedding=embedding,
    collection_name="multiquery_retriever_demo",
    persist_directory="./chroma_db_multiquery"
)


# ============================================================
# Normal Similarity Retriever
# ============================================================

similarity_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k": 5
    }
)


# ============================================================
# Hugging Face LLM
# ============================================================

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=0.1,
    max_new_tokens=256
)

chat_model = ChatHuggingFace(
    llm=llm
)


# ============================================================
# MultiQuery Retriever
# ============================================================

multiquery_retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(
        search_kwargs={
            "k": 5
        }
    ),
    llm=chat_model
)


# ============================================================
# Query
# ============================================================

query = "How to improve energy levels and maintain balance?"


# ============================================================
# Similarity Search
# ============================================================

similarity_results = similarity_retriever.invoke(query)


# ============================================================
# MultiQuery Retrieval
# ============================================================

multiquery_results = multiquery_retriever.invoke(query)


# ============================================================
# Print Similarity Results
# ============================================================

print("\n" + "=" * 60)
print("SIMILARITY RETRIEVER RESULTS")
print("=" * 60)

for i, doc in enumerate(similarity_results):
    print(f"\nSimilarity Result {i + 1}")
    print("Source:", doc.metadata.get("source"))
    print("Content:", doc.page_content)


# ============================================================
# Print MultiQuery Results
# ============================================================

print("\n" + "=" * 60)
print("MULTIQUERY RETRIEVER RESULTS")
print("=" * 60)

for i, doc in enumerate(multiquery_results):
    print(f"\nMultiQuery Result {i + 1}")
    print("Source:", doc.metadata.get("source"))
    print("Content:", doc.page_content)