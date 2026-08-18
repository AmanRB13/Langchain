"""
COMPREHENSIVE GUIDE TO LANGCHAIN RUNNABLES
=========================================
Runnables are the core building blocks of LangChain. Every component
(prompt, model, parser, function) can be made "runnable" so it can be
chained, batched, streamed, and invoked in a standard way.

KEY CONCEPTS
------------
1. RunnableSequence  : chain things together (A | B | C)
2. RunnableParallel  : run branches at the same time (dict)
3. RunnablePassthrough : pass input through unchanged (keep data flowing)
4. RunnableLambda    : wrap any plain Python function
5. RunnableBranch    : choose a path based on a condition
6. invoke / batch / stream : the three main execution modes
7. .pipe() and | operator : two ways to build sequences

EVERY runnable supports:
  .invoke(input)          -> single result
  .batch([input1,...])    -> list of results (faster, parallel)
  .stream(input)          -> yield chunks as they come
  .ainvoke/.abatch/.astream -> async versions
  .get_graph()            -> visualize the chain
"""

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
    RunnableBranch,
)

load_dotenv()

# ---------- Setup the LLM once ----------
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=200,
    temperature=0.7,
)
model = ChatHuggingFace(llm=llm)
parser = StrOutputParser()

print("=" * 60)
print("1. RUNNABLE SEQUENCE  (A | B | C)")
print("=" * 60)
# A chain is a sequence: prompt -> model -> parser
prompt = PromptTemplate(
    template="Write a short poem about {topic}",
    input_variables=["topic"],
)
chain = prompt | model | parser          # the | operator builds a RunnableSequence
result = chain.invoke({"topic": "AI"})
print("Poem:\n", result, "\n")

# The same thing written the explicit way:
chain2 = RunnableSequence(prompt, model, parser)
print("Sequence result matches:", chain2.invoke({"topic": "AI"}) == result, "\n")

print("=" * 60)
print("2. INVOKE vs BATCH vs STREAM")
print("=" * 60)
# invoke: one input -> one output
single = chain.invoke({"topic": "ocean"})
print("invoke() single result OK\n")

# batch: list of inputs -> list of outputs (runs in parallel)
many = chain.batch([{"topic": "ocean"}, {"topic": "space"}, {"topic": "music"}])
print(f"batch() returned {len(many)} results\n")

# stream: yields output tokens as they are generated
print("stream() output chunks:")
for chunk in chain.stream({"topic": "rain"}):
    print(chunk, end="", flush=True)
print("\n")

print("=" * 60)
print("3. RUNNABLE PARALLEL  (run branches at once)")
print("=" * 60)
prompt_tweet = PromptTemplate(
    template="Write a tweet about {topic}", input_variables=["topic"]
)
prompt_linkedin = PromptTemplate(
    template="Write a LinkedIn post about {topic}", input_variables=["topic"]
)
parallel = RunnableParallel(
    tweet=RunnableSequence(prompt_tweet, model, parser),
    linkedin=RunnableSequence(prompt_linkedin, model, parser),
)
res = parallel.invoke({"topic": "AI"})
print("Tweet:    ", res["tweet"][:60], "...")
print("LinkedIn: ", res["linkedin"][:60], "...\n")

# A dict of runnables is automatically a RunnableParallel too:
parallel2 = {
    "a": prompt_tweet | model | parser,
    "b": prompt_linkedin | model | parser,
}
print("Dict = parallel too:", type(parallel2).__name__ if hasattr(parallel2, "invoke") else "no")

print("=" * 60)
print("4. RUNNABLE PASSTHROUGH  (keep data flowing)")
print("=" * 60)
# Passes input through unchanged so downstream steps can reuse it.
chain_with_passthrough = (
    RunnablePassthrough.assign(word_count=lambda x: len(x["topic"].split()))
    | prompt
    | model
    | parser
)
r = chain_with_passthrough.invoke({"topic": "AI is everywhere"})
print("Passthrough chain ran. word_count injected and poem generated.\n")

print("=" * 60)
print("5. RUNNABLE LAMBDA  (wrap any python function)")
print("=" * 60)
upper = RunnableLambda(lambda x: x.upper())
trim = RunnableLambda(lambda s: s.strip()[:50])
custom = RunnableSequence(upper, trim)
print("Lambda output:", custom.invoke("   hello world   "), "\n")

print("=" * 60)
print("6. RUNNABLE BRANCH  (conditional routing)")
print("=" * 60)
def is_question(x: str) -> bool:
    return x.strip().endswith("?")

long_chain = prompt | model | parser
short_chain = RunnableLambda(lambda q: f"Short reply to: {q}")
branch = RunnableBranch(
    (lambda x: is_question(x), long_chain),   # if question -> long chain
    short_chain,                               # else -> short chain
)
print("Question ->", type(branch.invoke("What is AI?")).__name__)
print("Statement ->", branch.invoke("Hello there"), "\n")

print("=" * 60)
print("7. COMPOSING EVERYTHING TOGETHER")
print("=" * 60)
# A realistic pipeline combining parallel + lambda + sequence
def summarize(text: str) -> str:
    return f"[SUMMARY] {text[:80]}..."

pipeline = (
    RunnablePassthrough.assign(
        tweet=prompt_tweet | model | parser,
        post=prompt_linkedin | model | parser,
    )
    | RunnableLambda(lambda d: {**d, "both": d["tweet"] + " | " + d["post"]})
    | RunnableLambda(lambda d: summarize(d["both"]))
)
final = pipeline.invoke({"topic": "Python"})
print("Pipeline result:\n", final)