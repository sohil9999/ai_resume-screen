from app.parser.text_parser import extract_text_from_txt
from app.llm.gemini_service import GeminiService


def main():

    job_description = extract_text_from_txt(
        "data/job_descriptions/ai_engineer.txt"
    )

    gemini = GeminiService()

    job_data = gemini.extract_job_data(job_description)

    print("\n===== JOB DATA =====")

    print("\nJob Title:")
    print(job_data.job_title)

    print("\nRequired Skills:")
    print(job_data.required_skills)

    print("\nPreferred Skills:")
    print(job_data.preferred_skills)

    print("\nRequired Experience:")
    print(job_data.required_years_experience)

    print("\nEducation:")
    print(job_data.education_requirements)

    print("\nResponsibilities:")
    for responsibility in job_data.responsibilities:
        print("-", responsibility)

    print("\nSummary:")
    print(job_data.summary)


if __name__ == "__main__":
    main()