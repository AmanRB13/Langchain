from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace   
from dotenv import load_dotenv
load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct", 
    task="text-generation",
    max_new_tokens=300 )
model = ChatHuggingFace(llm=llm)
messages = [
 SystemMessage(content="You are a helpful assistant."),
 HumanMessage(content="Hello! Can you help me with my research paper?"),
]
result = model.invoke(messages)
messages.append(AIMessage(content=result.content))
print(messages)
