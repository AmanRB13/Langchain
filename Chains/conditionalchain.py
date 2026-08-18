from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser,StrOutputParser
from pydantic import BaseModel, Field
import os
from typing import Literal
from langchain_core.runnables import RunnableBranch,RunnableLambda

load_dotenv()


# -------------------------------
# Hugging Face Model
# -------------------------------

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    temperature=0.1,
    max_new_tokens=100,
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model = ChatHuggingFace(llm=llm)


# -------------------------------
# Pydantic Schema
# -------------------------------

class Feedback(BaseModel):
    sentiment: Literal["Positive", "Negative", "Neutral"] = Field(
        description="Sentiment of the feedback"
    )


# -------------------------------
# Pydantic Output Parser
# -------------------------------

parser = PydanticOutputParser(
    pydantic_object=Feedback
)

parser1 = StrOutputParser()


# -------------------------------
# Prompt
# -------------------------------

prompt = PromptTemplate(
    template="""
Classify the following feedback into exactly one of these sentiments:
Positive, Negative, Neutral.

Feedback:
{feedback}

{format_instructions}
""",
    input_variables=["feedback"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)


# -------------------------------
# Chain
# -------------------------------

classifier_chain = prompt | model | parser

prompt2 = PromptTemplate(
    template = " Genrate the appropriate resoponse to the positive \nFeedback: {feedback}",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template = " Genrate the appropriate resoponse to the negative \nFeedback: {feedback}",
    input_variables=["feedback"]    
)


branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "Positive", prompt2 | model | parser1),
    (lambda x: x.sentiment == "Negative", prompt3 | model | parser1),
    RunnableLambda(lambda x: "Could not find the sentiment ")
)

# -------------------------------
# Invoke
# -------------------------------

final_chain = classifier_chain | branch_chain
result = final_chain.invoke({"feedback": "The product is great and I love it!"})
print(result)
print(final_chain.get_graph().print_ascii())