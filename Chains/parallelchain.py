from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
import os

load_dotenv()


# -------------------------------
# Hugging Face Model 1
# -------------------------------

llm1 = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
   
    temperature=0.5,
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model1 = ChatHuggingFace(llm=llm1)


# -------------------------------
# Hugging Face Model 2
# -------------------------------

llm2 = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    
    temperature=0.7,
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

model2 = ChatHuggingFace(llm=llm2)


# -------------------------------
# Prompts
# -------------------------------

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text\n{text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="Generate 5 short question answers from the following text\n{text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into a single document\n"
             "notes -> {notes}\n"
             "quiz -> {quiz}",
    input_variables=["notes", "quiz"]
)


# -------------------------------
# Parser
# -------------------------------

parser = StrOutputParser()


# -------------------------------
# Parallel Chain
# -------------------------------

parallel_chain = RunnableParallel({
    "notes": prompt1 | model1 | parser,
    "quiz": prompt2 | model2 | parser
})


# -------------------------------
# Merge Chain
# -------------------------------

merge_chain = prompt3 | model1 | parser


# -------------------------------
# Complete Chain
# -------------------------------

chain = parallel_chain | merge_chain


# -------------------------------
# Input Text
# -------------------------------

text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation.

The support vector machines in scikit-learn support both dense and sparse sample vectors as input.
"""


# -------------------------------
# Invoke Chain
# -------------------------------

result = chain.invoke({"text": text})

print(result)


# -------------------------------
# Display Chain Graph
# -------------------------------

chain.get_graph().print_ascii()