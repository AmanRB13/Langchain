from langchain_huggingface import HuggingFaceEmbeddings
os.environ["HF_HOME"] = "D:/huggingface1"

huggingface_embeddings = HuggingFaceEmbeddings(model_name ="sentence-transformers/all-MiniLM-L6-v2")
documents = ["This is a test document.", "This is another test document.","this is a third test document."]
vector=huggingface_embeddings.embed_documents(documents)
print(str(vector))


