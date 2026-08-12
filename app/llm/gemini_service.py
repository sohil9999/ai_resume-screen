from app.cache_service import CacheService
import os
import json

from dotenv import load_dotenv
from google import genai

from app.models.schemas import (
    ResumeData,
    JobData,
    CandidateAnalysis
)


load_dotenv()


class GeminiService:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set in the .env file"
            )

        self.client = genai.Client(
            api_key=api_key
        )
        self.cache = CacheService()

    # ---------------------------------------------------------
    # General Gemini generation
    # ---------------------------------------------------------

    def generate(
        self,
        prompt: str
    ) -> str:

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    # ---------------------------------------------------------
    # Resume extraction
    # ---------------------------------------------------------

    def extract_resume_data(
        self,
        resume_text: str
    ) -> ResumeData:

        # ---------------------------------------------------------
        # Check cache first
        # ---------------------------------------------------------

        cache_key = self.cache.create_key(
            resume_text,
            "resume"
        )

        # Check if data is already cached
        cached_data = self.cache.get(cache_key)
        if cached_data:
            return ResumeData.model_validate(cached_data)

        prompt = f"""
You are an expert resume information extraction system.

Analyze the resume and extract structured information.

IMPORTANT RULES:

1. Extract ONLY information actually present.
2. NEVER invent information.
3. If information is missing, return an empty string "".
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

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        response_text = self._clean_json_response(
            response.text
        )

        data = json.loads(response_text)

        data = self._normalize_resume_data(
            data
        )

        self.cache.set(cache_key, data)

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

        cache_key = self.cache.create_key(
            job_description,
            "job"
        )

        cached_data = self.cache.get(cache_key)
        if cached_data:
            return JobData.model_validate(cached_data)

        prompt = f"""
You are an expert job description information
extraction system.

Analyze the job description.

IMPORTANT RULES:

1. Extract ONLY explicitly stated information.
2. Do not invent requirements.
3. Separate required and preferred skills.
4. Extract the minimum required years of experience.
5. If information is missing, return an empty string or
   empty list.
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

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        response_text = self._clean_json_response(
            response.text
        )

        data = json.loads(response_text)

        data = self._normalize_job_data(
            data
        )

        self.cache.set(cache_key, data)

        return JobData.model_validate(
            data
        )

    # ---------------------------------------------------------
    # Candidate analysis
    # ---------------------------------------------------------

    def analyze_candidate(
        self,
        job_data: JobData,
        resume_data: ResumeData
    ) -> CandidateAnalysis:

        input_content = job_data.model_dump_json() + resume_data.model_dump_json()
        cache_key = self.cache.create_key(
            input_content,
            "analysis"
        )

        cached_data = self.cache.get(cache_key)
        if cached_data:
            return CandidateAnalysis.model_validate(cached_data)

        prompt = f"""
You are an expert technical recruiter.

Analyze a candidate against a job description.

Your task is to identify:

1. Required skills the candidate has.
2. Required skills the candidate is missing.
3. Preferred skills the candidate has.
4. Preferred skills the candidate is missing.
5. Candidate strengths.
6. Candidate gaps.
7. A concise overall assessment.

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

Return exactly this structure:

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
{job_data.required_years_experience} years

Education Requirements:
{job_data.education_requirements}

Responsibilities:
{job_data.responsibilities}

JOB SUMMARY:
{job_data.summary}


CANDIDATE:

Name:
{resume_data.name}

Skills:
{resume_data.skills}

Total Experience:
{resume_data.total_years_experience} years

Experience:
{resume_data.experience}

Education:
{resume_data.education}

Resume Summary:
{resume_data.summary}
"""

        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        response_text = self._clean_json_response(
            response.text
        )

        data = json.loads(
            response_text
        )

        data = self._normalize_candidate_analysis(
            data
        )

        self.cache.set(cache_key, data)

        return CandidateAnalysis.model_validate(
            data
        )

    # ---------------------------------------------------------
    # Normalize resume data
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
    # Normalize job data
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
    # Normalize candidate analysis
    # ---------------------------------------------------------

    def _normalize_candidate_analysis(
        self,
        data: dict
    ) -> dict:

        list_fields = [
            "matched_required_skills",
            "missing_required_skills",
            "matched_preferred_skills",
            "missing_preferred_skills",
            "strengths",
            "gaps"
        ]

        for field in list_fields:

            if data.get(field) is None:
                data[field] = []

        if data.get(
            "overall_assessment"
        ) is None:

            data["overall_assessment"] = ""

        return data

    # ---------------------------------------------------------
    # Clean Gemini JSON response
    # ---------------------------------------------------------

    def _clean_json_response(
        self,
        response_text: str
    ) -> str:

        response_text = response_text.strip()

        if response_text.startswith("```"):

            response_text = response_text.replace(
                "```json",
                ""
            )

            response_text = response_text.replace(
                "```",
                ""
            )

            response_text = response_text.strip()

        return response_text