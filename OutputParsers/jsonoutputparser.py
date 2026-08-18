from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template1 = PromptTemplate(
    template="Give me the name, age and city of a fictional person \n {format_instructions}",

    input_variables=[],
    partial_variables={'format_instructions' : parser.get_format_instructions()}

)

chain = template1 | model | parser
result = chain.invoke({})
print(result)
print(result['name'])

# Main problem is that there is no way to get the desired fornat 