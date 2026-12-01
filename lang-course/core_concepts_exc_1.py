from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


def excersise_first_chain():

    # 1. Create the 3 bricks
    model = init_chat_model("google_genai:gemini-2.5-flash")
    prompt = ChatPromptTemplate.from_template(
        "genarate market tagleine for given product name : {product name} and target audience: {target audience}"
    )
    parser = StrOutputParser()

    # 2. Snap them together
    chain = prompt | model | parser

    # 3. Press Start
    print(
        chain.invoke(
            {"product name": "Smartphone", "target audience": "Tech enthusiasts"}
        )
    )


if __name__ == "__main__":
    excersise_first_chain()
