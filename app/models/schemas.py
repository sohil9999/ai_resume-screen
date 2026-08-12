from pydantic import BaseModel, Field
from typing import Optional


class Experience(BaseModel):
    company: Optional[str] = ""
    role: Optional[str] = ""
    years: float = 0.0
    description: Optional[str] = ""


class Education(BaseModel):
    degree: Optional[str] = ""
    institution: Optional[str] = ""
    year: Optional[str] = ""


class ResumeData(BaseModel):
    name: Optional[str] = ""
    email: Optional[str] = ""
    phone: Optional[str] = ""

    skills: list[str] = Field(
        default_factory=list
    )

    experience: list[Experience] = Field(
        default_factory=list
    )

    total_years_experience: float = 0.0

    education: list[Education] = Field(
        default_factory=list
    )

    summary: Optional[str] = ""


class JobData(BaseModel):
    job_title: Optional[str] = ""

    required_skills: list[str] = Field(
        default_factory=list
    )

    preferred_skills: list[str] = Field(
        default_factory=list
    )

    required_years_experience: float = 0.0

    education_requirements: list[str] = Field(
        default_factory=list
    )

    responsibilities: list[str] = Field(
        default_factory=list
    )

    summary: Optional[str] = ""


class CandidateAnalysis(BaseModel):
    matched_required_skills: list[str] = Field(
        default_factory=list
    )

    missing_required_skills: list[str] = Field(
        default_factory=list
    )

    matched_preferred_skills: list[str] = Field(
        default_factory=list
    )

    missing_preferred_skills: list[str] = Field(
        default_factory=list
    )

    strengths: list[str] = Field(
        default_factory=list
    )

    gaps: list[str] = Field(
        default_factory=list
    )

    overall_assessment: str = ""