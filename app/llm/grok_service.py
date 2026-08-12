import os
import json

from dotenv import load_dotenv
from xai_sdk import Client
from xai_sdk.chat import system, user

from app.models.schemas import (
    ResumeData,
    JobData,
    CandidateAnalysis
)


load_dotenv()


class GrokService:

    def __init__(self):

        api_key = os.getenv("XAI_API_KEY")

        if not api_key:
            raise ValueError(
                "XAI_API_KEY is not set in the .env file"
            )

        self.client = Client(
            api_key=api_key
        )

        self.model = "grok-4.5"

    # ---------------------------------------------------------
    # General text generation
    # ---------------------------------------------------------

    def generate(
        self,
        prompt: str
    ) -> str:

        chat = self.client.chat.create(
            model=self.model
        )

        chat.append(
            user(prompt)
        )

        response = chat.sample()

        return response.content

    # ---------------------------------------------------------
    # Resume extraction
    # ---------------------------------------------------------

    def extract_resume_data(
        self,
        resume_text: str
    ) -> ResumeData:

        prompt = f"""
You are an expert resume information extraction system.

Analyze the resume and extract structured information.

IMPORTANT RULES:

1. Extract ONLY information actually present.
2. NEVER invent information.
3. If information is missing, use an empty string.
4. Never return null.
5. Calculate total years of professional experience.
6. If experience cannot be determined, use 0.
7. Return ONLY valid JSON.
8. Do not include markdown.

Use exactly this structure:

{{
    "name": "",
    "email": "",
    "phone": "",
    "skills": [],
    "experience": [
        {{
            "company": "",
            "role": "",
            "years": 0.0,
            "description": ""
        }}
    ],
    "total_years_experience": 0.0,
    "education": [
        {{
            "degree": "",
            "institution": "",
            "year": ""
        }}
    ],
    "summary": ""
}}

Resume:

{resume_text}
"""

        response_text = self.generate(
            prompt
        )

        response_text = (
            self._clean_json_response(
                response_text
            )
        )

        data = json.loads(
            response_text
        )

        data = self._normalize_resume_data(
            data
        )

        return ResumeData.model_validate(
            data
        )

    # ---------------------------------------------------------
    # Job description extraction
    # ---------------------------------------------------------

    def extract_job_data(
        self,
        job_description: str
    ) -> JobData:

        prompt = f"""
You are an expert job description information
extraction system.

Analyze the job description.

IMPORTANT RULES:

1. Extract ONLY explicitly stated information.
2. Do not invent requirements.
3. Separate required and preferred skills.
4. Extract the minimum required years of experience.
5. If information is missing, use an empty string,
   empty list, or 0.
6. Never return null.
7. Return ONLY valid JSON.
8. Do not include markdown.

Use exactly this structure:

{{
    "job_title": "",
    "required_skills": [],
    "preferred_skills": [],
    "required_years_experience": 0.0,
    "education_requirements": [],
    "responsibilities": [],
    "summary": ""
}}

Job Description:

{job_description}
"""

        response_text = self.generate(
            prompt
        )

        response_text = (
            self._clean_json_response(
                response_text
            )
        )

        data = json.loads(
            response_text
        )

        data = self._normalize_job_data(
            data
        )

        return JobData.model_validate(
            data
        )

    # ---------------------------------------------------------
    # Candidate reasoning
    # ---------------------------------------------------------

    def analyze_candidate(
        self,
        job_data: JobData,
        resume_data: ResumeData
    ) -> CandidateAnalysis:

        prompt = f"""
You are an expert technical recruiter.

Analyze this candidate against the job description.

Identify:

1. Required skills the candidate has.
2. Required skills the candidate is missing.
3. Preferred skills the candidate has.
4. Preferred skills the candidate is missing.
5. Candidate strengths.
6. Candidate gaps.
7. Overall assessment.

IMPORTANT RULES:

1. Use ONLY information provided below.
2. Do not invent candidate experience.
3. Do not assume a skill exists if it is not listed.
4. Do not reject a candidate solely because a preferred
   skill is missing.
5. Be objective and concise.
6. Return ONLY valid JSON.
7. Never return null.
8. Do not include markdown.

Return exactly:

{{
    "matched_required_skills": [],
    "missing_required_skills": [],
    "matched_preferred_skills": [],
    "missing_preferred_skills": [],
    "strengths": [],
    "gaps": [],
    "overall_assessment": ""
}}

JOB DESCRIPTION:

Job Title:
{job_data.job_title}

Required Skills:
{job_data.required_skills}

Preferred Skills:
{job_data.preferred_skills}

Required Experience:
{job_data.required_years_experience}

Education:
{job_data.education_requirements}

Responsibilities:
{job_data.responsibilities}

Summary:
{job_data.summary}


CANDIDATE:

Name:
{resume_data.name}

Skills:
{resume_data.skills}

Experience:
{resume_data.total_years_experience}

Education:
{resume_data.education}

Summary:
{resume_data.summary}
"""

        response_text = self.generate(
            prompt
        )

        response_text = (
            self._clean_json_response(
                response_text
            )
        )

        data = json.loads(
            response_text
        )

        data = (
            self._normalize_candidate_analysis(
                data
            )
        )

        return CandidateAnalysis.model_validate(
            data
        )

    # ---------------------------------------------------------
    # Resume normalization
    # ---------------------------------------------------------

    def _normalize_resume_data(
        self,
        data: dict
    ) -> dict:

        for field in [
            "name",
            "email",
            "phone",
            "summary"
        ]:

            if data.get(field) is None:
                data[field] = ""

        for experience in data.get(
            "experience",
            []
        ):

            for field in [
                "company",
                "role",
                "description"
            ]:

                if experience.get(field) is None:
                    experience[field] = ""

            if experience.get("years") is None:
                experience["years"] = 0.0

        for education in data.get(
            "education",
            []
        ):

            for field in [
                "degree",
                "institution",
                "year"
            ]:

                if education.get(field) is None:
                    education[field] = ""

        if data.get(
            "total_years_experience"
        ) is None:

            data["total_years_experience"] = 0.0

        return data

    # ---------------------------------------------------------
    # Job normalization
    # ---------------------------------------------------------

    def _normalize_job_data(
        self,
        data: dict
    ) -> dict:

        if data.get("job_title") is None:
            data["job_title"] = ""

        if data.get(
            "required_years_experience"
        ) is None:

            data["required_years_experience"] = 0.0

        for field in [
            "required_skills",
            "preferred_skills",
            "education_requirements",
            "responsibilities"
        ]:

            if data.get(field) is None:
                data[field] = []

        if data.get("summary") is None:
            data["summary"] = ""

        return data

    # ---------------------------------------------------------
    # Candidate analysis normalization
    # ---------------------------------------------------------

    def _normalize_candidate_analysis(
        self,
        data: dict
    ) -> dict:

        for field in [
            "matched_required_skills",
            "missing_required_skills",
            "matched_preferred_skills",
            "missing_preferred_skills",
            "strengths",
            "gaps"
        ]:

            if data.get(field) is None:
                data[field] = []

        if data.get(
            "overall_assessment"
        ) is None:

            data["overall_assessment"] = ""

        return data

    # ---------------------------------------------------------
    # Clean JSON
    # ---------------------------------------------------------

    def _clean_json_response(
        self,
        response_text: str
    ) -> str:

        response_text = (
            response_text.strip()
        )

        if response_text.startswith(
            "```"
        ):

            response_text = (
                response_text
                .replace(
                    "```json",
                    ""
                )
            )

            response_text = (
                response_text
                .replace(
                    "```",
                    ""
                )
            )

            response_text = (
                response_text.strip()
            )

        return response_text