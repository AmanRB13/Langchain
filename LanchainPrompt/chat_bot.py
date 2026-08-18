from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import load_prompt
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv()
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct", 
    task="text-generation",
    max_new_tokens=300 )
model = ChatHuggingFace(llm=llm)
chat_history = [
    SystemMessage(content="You are a helpful AI assistant."),
]
while True :
    user_input = input('Hi :')
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'exit':
        break
    result = model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print('Ai Response :', result.content)
print(chat_history)





