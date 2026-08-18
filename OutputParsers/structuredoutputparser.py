from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

schema = [
    ResponseSchema(name="fact1", description="The name of the fictional person"),
    ResponseSchema(name="fact2", description="The age of the fictional person"),
    ResponseSchema(name="fact3", description="The city of the fictional person")
]

parser = StructuredOutputParser.from_response_schemas(schema)

template1 = PromptTemplate(
    template="Give me the facts on the {topic} \n {format_instructions}",

    input_variables=['topic'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}

)

chain = template1 | model | parser
result = chain.invoke({'topic':"Black Hole"})
print(result)
# main problem is that there is no way to get the data vaidation