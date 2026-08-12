from app.parser.text_parser import extract_text_from_txt
from app.llm.gemini_service import GeminiService


def main():

    resume_text = extract_text_from_txt(
        "data/resumes/sample_resume.txt"
    )

    gemini = GeminiService()

    resume_data = gemini.extract_resume_data(resume_text)

    print("\n===== EXTRACTED RESUME =====")

    print("\nName:")
    print(resume_data.name)

    print("\nEmail:")
    print(resume_data.email)

    print("\nSkills:")
    print(resume_data.skills)

    print("\nExperience:")
    for experience in resume_data.experience:
        print(experience)

    print("\nEducation:")
    for education in resume_data.education:
        print(education)

    print("\nSummary:")
    print(resume_data.summary)


if __name__ == "__main__":
    main()