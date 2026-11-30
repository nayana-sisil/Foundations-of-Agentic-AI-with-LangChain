from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()


def main():
    print("Hello from lang-course!")

    model = init_chat_model("google_genai:gemini-2.5-flash")

    response = model.invoke("Why do parrots talk?")
    print(response.content)


if __name__ == "__main__":
    main()
