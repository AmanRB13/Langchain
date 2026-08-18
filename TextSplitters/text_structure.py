from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
)

result =  splitter.split_text('This is a test string to demonstrate the functionality of the RecursiveCharacterTextSplitter. It will split this text into smaller chunks based on the specified chunk size and overlap parameters. The splitter will ensure that the text is divided in a way that maintains the context and meaning of the original content, making it easier to process and analyze in subsequent steps.')
print(result)