from app.llm.gemini_service import GeminiService


def main():

    gemini = GeminiService()

    response = gemini.generate(
        "Explain in one sentence what an AI resume screening system does."
    )

    print("\nGemini response:")
    print(response)


if __name__ == "__main__":
    main()