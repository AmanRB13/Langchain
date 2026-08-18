from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough,RunnableParallel,RunnableSequence,RunnableLambda

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500,
    temperature=0.7
)
model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()

def word_count(text) :
    return len(text.split())

prompt1 = PromptTemplate(
    template = 'Give me the joke on the -{topic}',
    input_variables = ['topic'], 
)

joke_gen_chains = RunnableSequence(prompt1,model,parser)

parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'word_count' : RunnableLambda(word_count)
})

final_chain = RunnableSequence(joke_gen_chains, parallel_chain)
result = final_chain.invoke({'topic': 'cricket'})    
print(result)