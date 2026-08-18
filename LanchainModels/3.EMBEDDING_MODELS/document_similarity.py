from langchain_huggingface import HuggingFaceEmbeddings
import os
from sklearn.metrics.pairwise import cosine_similarity



embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

docs = [
    "Python is a programming language.",
    "Python is used for software development.",
    "I like eating pizza."
]
query= 'Python is great for data science.'

embedding_values = embedding_model.embed_documents(docs)

similarity_1_2 = cosine_similarity([embedding_values[0]],[embedding_values[1]])[0][0]
similarity_1_3 = cosine_similarity([embedding_values[0]],[embedding_values[2]])[0][0]

print(f"Similarity between doc 1 and doc 2: {similarity_1_2}")
print(f"Similarity between doc 1 and doc 3: {similarity_1_3}")

query_embedding = embedding_model.embed_query(query)

similarities = cosine_similarity([query_embedding],embedding_values)
# print("similarites between query and documents:")
# print(similarities)
# print(f"Similarityy betwen document q and query is : {similarities[0][0]}")
# print(f"Similarityy betwen document 2 and query is : {similarities[0][1]}")
# print(f"Similarityy betwen document 3 and query is : {similarities[0][2]}")
# print(f"Most similar document to the query is : {docs[similarities.argmax()]}")
print('Query is :',query)
print('Similarity scores between query and documents is \n')

for i,score in enumerate(similarities[0]):
    print(f"similarity between query and document {i+1} is : {score}")

best = similarities[0].argmax()
print(f"most similar document to the query is {docs[best]}")