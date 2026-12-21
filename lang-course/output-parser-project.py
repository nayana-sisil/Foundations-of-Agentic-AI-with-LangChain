from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from pydantic import BaseModel, Field

load_dotenv()


class ProductReview(BaseModel):
    rating: int | None = Field(description="Product rating from 1 to 5", ge=1, le=5)

    sentiment: Literal["positive", "negative"]

    key_points: list[str]


agent = create_agent(
    model="google_genai:gemini-2.5-flash", tools=[], response_format=ProductReview
)


result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": """
            Analyze this review:

            This product is excellent.
            It arrived quickly, but it was expensive.
            I would give it 5 stars.
            """,
            }
        ]
    }
)

structured_result = result["structured_response"]


print(structured_result.rating)

print(structured_result.sentiment)

print(structured_result.key_points)
