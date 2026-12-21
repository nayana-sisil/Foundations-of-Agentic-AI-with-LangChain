from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from pydantic import BaseModel, Field

load_dotenv()


class UserInfo(BaseModel):
    name: str
    email: str
    age: int


user = UserInfo(name="John Doe", email="john@example.com", age=25)


# Provider Strategy

agent = create_agent(
    model="google_genai:gemini-2.5-flash",
    tools=[],
    response_format=ProviderStrategy(UserInfo),
)

# What types of schemas does LangChain support?

# Pydantic Models

class ProductReview(BaseModel):
    rating: int = Field(description="Rating from 1 to 5")

    sentiment: str = Field(description="Overall sentiment")
    
    review: str = Field(description="Detailed review text")

