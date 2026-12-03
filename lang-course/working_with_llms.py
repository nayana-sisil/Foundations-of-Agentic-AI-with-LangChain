from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage


def simple_llm():

    model = init_chat_model("google_genai:gemini-2.5-flash")

    system_msg = SystemMessage("You are a helpful assistant.")
    human_msg = HumanMessage("Hello, how are you?")

    # Use with chat models
    messages = [system_msg, human_msg]
    response = model.invoke(messages)  # Returns AIMessage

    messages.append(response)

    print("=== Conversation so far ===")
    for msg in messages:
        print(f"{msg.type}: {msg.content}")

    new_human_msg = HumanMessage("What is the capital of France?")
    messages.append(new_human_msg)

    response = model.invoke(messages)
    print(response.content)


def multiple_models():

    model1 = init_chat_model("google_genai:gemini-2.5-flash")
    model2 = init_chat_model("google_genai:gemini-2.5-flash")

    system_msg = SystemMessage("You are a helpful assistant.")
    human_msg = HumanMessage("Hello, how are you?")

    # Use with chat models
    messages1 = [system_msg, human_msg]
    messages2 = [system_msg, human_msg]
    response1 = model1.invoke(messages1)  # Returns AIMessage
    response2 = model2.invoke(messages2)  # Returns AIMessage

    messages1.append(response1)
    messages2.append(response2)

    print("=== Conversation with model 1 so far ===")
    for msg in messages1:
        print(f"{msg.type}: {msg.content}")

    print("=== Conversation with model 2 so far ===")
    for msg in messages2:
        print(f"{msg.type}: {msg.content}")

    new_human_msg = HumanMessage("What is the capital of France?")
    messages1.append(new_human_msg)
    messages2.append(new_human_msg)

    print("=== responses with model 1 after new message ===")

    response1 = model1.invoke(messages1)
    print(response1.content)

    print("=== responses with model 2 after new message ===")

    response2 = model2.invoke(messages2)
    print(response2.content)


if __name__ == "__main__":
    # simple_llm()
    multiple_models()
