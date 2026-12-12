
from src.rag_pipeline import CampusAssistRAG


def main():

    print("\nCampusAssist AI")

    print("Ask your campus-related questions.")

    print("Type 'exit' to stop.\n")

    assistant = CampusAssistRAG()

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("Goodbye!")

            break

        result = assistant.ask(question)

        print("\nCampusAssist AI:")

        print(result["answer"])

        print("\nAnswerable:", result["answerable"])

        print(
            "Confidence:",
            result["confidence"]
        )

        print("\nSources:")

        for source in result["sources"]:

            print(
                f'- {source["document_id"]}: '
                f'{source["title"]}'
            )

        print("\nMonitoring Metrics:")

        print(result["metrics"])


if __name__ == "__main__":
    main()
