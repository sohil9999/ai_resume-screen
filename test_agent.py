from app.resume_screening_agent import ResumeScreeningAgent


def main():

    agent = ResumeScreeningAgent()

    job_data, ranked_candidates = agent.screen_resumes(
        job_description_path=(
            "data/job_descriptions/ai_engineer.txt"
        ),
        resume_directory=(
            "data/resumes"
        ),
        top_k=10
    )

    print("\n")
    print("========================================")
    print("           FINAL RANKING")
    print("========================================")

    for index, candidate in enumerate(
        ranked_candidates,
        start=1
    ):

        print(
            f"\n#{index} "
            f"{candidate['name']}"
        )

        print(
            f"File: "
            f"{candidate['file']}"
        )

        print(
            f"Skill Score: "
            f"{candidate['skill_score']:.2f}"
        )

        print(
            f"Experience Score: "
            f"{candidate['experience_score']:.2f}"
        )

        print(
            f"Semantic Score: "
            f"{candidate['semantic_score']:.2f}"
        )

        print(
            f"Education Score: "
            f"{candidate['education_score']:.2f}"
        )

        print(
            f"FINAL SCORE: "
            f"{candidate['final_score']:.2f}"
        )


if __name__ == "__main__":
    main()