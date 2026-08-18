from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.1
)

result = llm.invoke(
    "Who is the pm of nepal?"
)

print(result.content[0]["text"])