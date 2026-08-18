from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal, Optional

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-32B",
    task="text-generation",
    max_new_tokens=500
)

model = ChatHuggingFace(llm=llm)


class Review(BaseModel):

    key_themes: list[str] = Field(
        description="Write down all the key themes discussed in the review in a list"
    )

    summary: str = Field(
        description="A brief summary of the review"
    )

    sentiment: Literal["pos", "neg", "neutral"] = Field(
        description="Return sentiment of the review"
    )

    pros: Optional[list[str]] = Field(
        default=None,
        description="Write down all the pros inside a list"
    )

    cons: Optional[list[str]] = Field(
        default=None,
        description="Write down all the cons inside a list"
    )

    name: Optional[str] = Field(
        default=None,
        description="Write the name of the reviewer"
    )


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
