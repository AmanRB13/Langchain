from langchain_community.document_loaders import DirectoryLoader,PyPDFLoader


loader = DirectoryLoader(
   path="IPV6",
   glob='*.pdf',
   loader_cls=PyPDFLoader 
)

docs = loader.load()

# if you have mutliple pdf files which will be diffficult to lead at memory all at once. So, YOU CAN use lazy load at that time 

print(docs[32].page_content)
print(len(docs))


