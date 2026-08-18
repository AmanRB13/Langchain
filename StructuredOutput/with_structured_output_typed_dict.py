from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Literal

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=500
)

model = ChatHuggingFace(llm=llm)


class Review(TypedDict):
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[
        Literal["positive", "negative", "neutral"],
        "The sentiment of the review"
    ]
    pros: Annotated[
        list[str],
        "The positive points mentioned in the review"
    ]
    cons: Annotated[
        list[str],
        "The negative points mentioned in the review"
    ]


structured_model = model.with_structured_output(Review)

review = """
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say,
it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes
everything lightning fast.

The 5000mAh battery easily lasts a full day and the 45W fast charging
is excellent.

The 200MP camera is stunning, especially in low light. However,
the phone is heavy and uncomfortable for one-handed use. The One UI
also contains bloatware, and the $1,300 price is expensive.

Review by Nitish Singh.
"""

result = structured_model.invoke(review)

print(result)