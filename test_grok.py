from app.llm.grok_service import GrokService


def main():

    grok = GrokService()

    response = grok.generate(
        "Say hello and confirm that the Grok API is working."
    )

    print("\n===== GROK RESPONSE =====")
    print(response)


if __name__ == "__main__":
    main()