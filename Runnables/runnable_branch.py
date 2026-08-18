from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence , RunnableBranch , RunnablePassthrough

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

prompt1 = PromptTemplate(
    template='Generate a report  about {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a summary about {topic}',
    input_variables=['topic']
)


parser = StrOutputParser()

report_gen_chain = RunnableSequence(prompt1, model, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split())>100,  prompt2 | model | parser),
    RunnablePassthrough()
    
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)
result = final_chain.invoke({'topic':'AI'})
print(result)