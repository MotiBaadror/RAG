import requests

def main():
    print("--- RAG Terminal Client (Type 'exit' to quit) ---")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        # Send to FastAPI
        try:
            response = requests.post(
                "http://localhost:8080/ask",
                params={"question": user_input}
            )
            data = response.json()
            print(f"AI: {data.get('answer')}\n")
        except Exception as e:
            print(f"Error: Could not connect to FastAPI. {e}")

if __name__ == "__main__":
    main()