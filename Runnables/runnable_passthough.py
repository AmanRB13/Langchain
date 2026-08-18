from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableParallel,RunnableSequence

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

prompt1 = PromptTemplate(
    template = 'Give me the joke on the -{topic}',
    input_variables = ['topic'],
)

prompt2 = PromptTemplate(
    template = 'Give a brief explanation about {joke}',
    input_variables = ['joke'],
)

joke_gen_chains = RunnableSequence(prompt1,model,parser)

parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'explanation' : RunnableSequence(prompt2,model,parser)
})

final_chain = RunnableSequence(joke_gen_chains, parallel_chain)
result = final_chain.invoke({'topic': 'cricket'})

print(result)