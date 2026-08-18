from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)
class Person(BaseModel):
    name : str = Field(description="The name of the fictional person")
    age : int = Field(description="The age of the fictional person")
    city : str = Field(description="The city of the fictional person")


parser = PydanticOutputParser(pydantic_object=Person)

template1 = PromptTemplate(
    template="Give me the name,age  and city of  the {country} person \n {format_instructions}",

    input_variables=['country'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}

)

chain = template1 | model | parser
result = chain.invoke({'country':"American"})
print(result)
