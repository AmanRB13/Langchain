from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-32B",
    task="text-generation",
    max_new_tokens=500
)

model = ChatHuggingFace(llm=llm)
review = """
Return ONLY valid JSON matching the provided schema.

I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say,
it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes
everything lightning fast—whether I’m gaming, multitasking, or editing
photos. The 5000mAh battery easily lasts a full day even with heavy use,
and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches,
though I don't use it often. What really blew me away is the 200MP camera—
the night mode is stunning, capturing crisp, vibrant images even in low
light. Zooming up to 100x actually works well for distant objects, but
anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed
use. Also, Samsung’s One UI still comes with bloatware. The $1,300 price
tag is also a hard pill to swallow.

Review by Nitish Singh.
"""

json_schema = {
    "title": "Review",
    "type": "object",
    "properties": {
        "key_themes": {
            "type": "array",
            "items": {"type": "string"}
        },
        "summary": {
            "type": "string"
        },
        "sentiment": {
            "type": "string",
            "enum": ["pos", "neg", "neutral"]
        },
        "pros": {
            "type": "array",
            "items": {"type": "string"}
        },
        "cons": {
            "type": "array",
            "items": {"type": "string"}
        },
        "name": {
            "type": "string"
        }
    },
    "required": [
        "key_themes",
        "summary",
        "sentiment",
        "pros",
        "cons",
        "name"
    ]
}

structured_model = model.with_structured_output(
    json_schema,
    method="json_mode"
)

result = structured_model.invoke(review)

print(result)