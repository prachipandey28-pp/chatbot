# chatbot.py
# Universal Local Chatbot using Hugging Face Instruction Model

from transformers import pipeline

class ChatMemory:
    def __init__(self, max_turns=5):
        self.max_turns = max_turns
        self.history = []

    def add(self, user, bot):
        self.history.append(f"User: {user}\nBot: {bot}")
        if len(self.history) > self.max_turns:
            self.history.pop(0)

    def get_context(self):
        return "\n".join(self.history)


def load_model():
    print("🔹 Loading model (google/flan-t5-large)... please wait")
    chatbot = pipeline("text2text-generation", model="google/flan-t5-large")
    print("✅ Model loaded successfully!\n")
    return chatbot


def main():
    print("🤖 Universal Chatbot — type /exit to quit\n")
    chatbot = load_model()
    memory = ChatMemory(max_turns=5)

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "/exit":
            print("Bot: Exiting chatbot. Goodbye!")
            break

        context = memory.get_context()
        prompt = f"{context}\nUser: {user_input}\nBot:"

        response = chatbot(
            prompt,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )[0]['generated_text']

        # Clean output
        bot_reply = response.strip().split("User:")[0].replace("Bot:", "").strip()

        print(f"Bot: {bot_reply}")
        memory.add(user_input, bot_reply)


if __name__ == "__main__":
    main()