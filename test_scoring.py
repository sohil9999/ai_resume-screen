from app.scoring.scoring_engine import ScoringEngine


def main():

    engine = ScoringEngine()

    skill_score = engine.calculate_skill_match(
        candidate_skills=[
            "Python",
            "Machine Learning",
            "NLP",
            "SQL",
            "Docker"
        ],
        required_skills=[
            "Python",
            "Machine Learning",
            "NLP",
            "SQL",
            "Docker"
        ],
        preferred_skills=[
            "AWS",
            "Kubernetes",
            "LangChain",
            "Generative AI"
        ]
    )

    experience_score = engine.calculate_experience_match(
        candidate_years=3,
        required_years=2
    )

    semantic_score = engine.calculate_semantic_score(
        similarity_score=0.7916
    )

    education_score = engine.calculate_education_match(
        candidate_education=[
            "B.Tech in Computer Science Engineering"
        ],
        required_education=[
            "Bachelor's degree in Computer Science"
        ]
    )

    final_score = engine.calculate_final_score(
        skill_score=skill_score,
        experience_score=experience_score,
        semantic_score=semantic_score,
        education_score=education_score
    )

    print("\n===== SCORING =====")

    print(f"Skill Score:       {skill_score:.2f}")
    print(f"Experience Score:  {experience_score:.2f}")
    print(f"Semantic Score:    {semantic_score:.2f}")
    print(f"Education Score:   {education_score:.2f}")

    print(f"\nFINAL SCORE:       {final_score:.2f}")


if __name__ == "__main__":
    main()