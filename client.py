import requests

def chat():
    url = "http://localhost:8000/query"
    print("--- Vanshitaaz RAG Terminal ---")
    print("Ask about the Sutra collection or type 'quit'.")

    while True:
        prompt = input("\nUser: ")
        if prompt.lower() in ["quit", "exit"]:
            break

        try:
            response = requests.post(url, json={"prompt": prompt})
            if response.status_code == 200:
                print(f"AI: {response.json()['answer']}")
            else:
                print(f"❌ Error: {response.status_code}")
        except Exception as e:
            print(f"❌ Connection Error: {e}")

if __name__ == "__main__":
    chat()