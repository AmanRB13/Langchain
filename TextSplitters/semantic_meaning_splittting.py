from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker


# --------------------------------
# Embedding Model
# --------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------
# Semantic Text Splitter
# --------------------------------

splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile"
)


# --------------------------------
# Text
# --------------------------------

text = """
Python is a popular programming language.
It is widely used for machine learning.
Python has many libraries for data science.

Mount Everest is the highest mountain in the world.
It is located in the Himalayas.
Nepal is famous for Mount Everest.

Football is a popular sport.
Millions of people watch football.
Football is played between two teams.
"""


# --------------------------------
# Split text
# --------------------------------

chunks = splitter.split_text(text)


# --------------------------------
# Display chunks
# --------------------------------

print("Number of chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i + 1} ---")
    print(chunk)