from langchain_community.retrievers import WikipediaRetriever

query = 'Artificial Intelligence'

retriever = WikipediaRetriever(
    lang='en',
    top_k_results=2,
)

results = retriever.invoke(query)
print(results)

for i,doc in enumerate(results):
    print(f"Result {i+1}:")
    print(f"Title: {doc.metadata['title']}")
    print(f"URL: {doc.metadata['url']}")
    print(f"Content: {doc.page_content[:500]}...")  # Print first 500 characters of content
    print("\n")