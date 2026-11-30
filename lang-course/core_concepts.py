from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


def demo_basic_chain():
    """
    Demonstrates a basic chain of operations.
    """
    # 1. Create the 3 bricks
    prompt = ChatPromptTemplate.from_template("Give me one tip for {activity}.")
    model = init_chat_model("google_genai:gemini-2.5-flash")
    parser = StrOutputParser()

    # 2. Snap them together
    chain = prompt | model | parser

    # 3. Press Start
    print(chain.invoke({"activity": "learning Python"}))


def demo_batch_chain():
    """
    Demonstrates a batch chain of operations.
    """
    # 1. Create the 3 bricks
    prompt = ChatPromptTemplate.from_template("Give me one tip for {activity}.")
    model = init_chat_model("google_genai:gemini-2.5-flash")
    parser = StrOutputParser()

    # 2. Snap them together
    chain = prompt | model | parser

    # 3. Press Start
    activities = [{"activity": "learning Python"}, {"activity": "learning JavaScript"}]

    results = chain.batch(activities)

    for item, tip in zip(activities, results):
        print(f"=== Tip for {item['activity']} ===")
        print(tip)
        print()


def demo_streaming_chain():
    """
    Demonstrates a streaming chain of operations.
    """
    # 1. Create the 3 bricks
    prompt = ChatPromptTemplate.from_template("Give me one tip for {activity}.")
    model = init_chat_model("google_genai:gemini-2.5-flash", streaming=True)
    parser = StrOutputParser()

    # 2. Snap them together
    chain = prompt | model | parser

    # 3. Press Start
    print(chain.invoke({"activity": "learning Python"}))


if __name__ == "__main__":
    # demo_basic_chain()
    # demo_batch_chain()
    demo_streaming_chain()
