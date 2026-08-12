import os
import json
import pytest
from unittest.mock import MagicMock, patch
from pydantic import ValidationError

from app.cache_service import CacheService
from app.models.schemas import ResumeData, JobData, Experience, Education, CandidateAnalysis
from app.scoring.scoring_engine import ScoringEngine, normalize_skill
from app.exporters.result_exporter import export_to_json, export_to_csv
from app.resume_screening_agent import ResumeScreeningAgent


# --- CacheService Tests ---
def test_cache_service(tmp_path):
    cache_dir = tmp_path / "cache"
    service = CacheService(cache_dir=str(cache_dir))
    
    # Test key creation
    key = service.create_key("test content", "test_ns")
    assert len(key) == 64  # SHA-256 hex is 64 chars
    
    # Test get empty cache
    assert service.get(key) is None
    
    # Test set & get
    data = {"name": "Test Candidate", "score": 95}
    service.set(key, data)
    assert service.get(key) == data
    
    # Test corruption recovery
    corrupt_file = cache_dir / f"{key}.json"
    with open(corrupt_file, "w") as f:
        f.write("corrupted content {")
    assert service.get(key) is None  # should ignore corruption and return None


# --- Schemas Validation Tests ---
def test_schemas_validation():
    # Valid resume data
    valid_resume = {
        "name": "Arjun",
        "email": "arjun@example.com",
        "total_years_experience": 3.5,
        "skills": ["python", "ml"],
        "experience": [{"company": "A", "role": "Dev", "years": 2.0, "description": "some text"}]
    }
    resume = ResumeData.model_validate(valid_resume)
    assert resume.name == "Arjun"
    assert resume.total_years_experience == 3.5
    
    # Invalid model raises ValidationError
    with pytest.raises(ValidationError):
        ResumeData.model_validate({"total_years_experience": "invalid_float"})


# --- Skill Normalization & Matching Tests ---
def test_skill_normalization():
    assert normalize_skill("NLP") == "nlp"
    assert normalize_skill("Natural Language Processing") == "nlp"
    assert normalize_skill("GenAI") == "generative ai"
    assert normalize_skill("scikit learn") == "scikit-learn"
    assert normalize_skill("sklearn") == "scikit-learn"
    assert normalize_skill("ReactJS") == "react"
    assert normalize_skill("React.js") == "react"
    assert normalize_skill("C++") == "c++"
    assert normalize_skill("C") == "c"
    assert normalize_skill("SQL") == "sql"
    assert normalize_skill("NoSQL") == "nosql"


def test_skill_scoring():
    engine = ScoringEngine()
    
    # All match
    score, matched_req, missing_req, matched_pref, missing_pref = engine.get_skill_match_details(
        candidate_skills=["Python", "nlp", "Docker"],
        required_skills=["Python", "NLP"],
        preferred_skills=["Docker", "AWS"]
    )
    assert "Python" in matched_req
    assert "NLP" in matched_req
    assert "Docker" in matched_pref
    assert "AWS" in missing_pref
    
    # Required is 80%, Preferred is 20%
    # required coverage = 2/2 = 1.0 (80 points), preferred coverage = 1/2 = 0.5 (10 points). Total = 90.
    assert score == 90.0


# --- Experience Scoring Tests ---
def test_experience_scoring():
    engine = ScoringEngine()
    assert engine.calculate_experience_match(5, 3) == 100.0
    assert engine.calculate_experience_match(1.5, 3) == 50.0
    assert engine.calculate_experience_match(0, 3) == 0.0
    assert engine.calculate_experience_match("3+ years", "2 years") == 100.0
    assert engine.calculate_experience_match("1.5 years", "3 years") == 50.0


# --- Education Scoring Tests ---
def test_education_scoring():
    engine = ScoringEngine()
    
    # Matching levels and major
    assert engine.calculate_education_match(
        candidate_education=["B.Tech in Computer Science"],
        required_education=["Bachelor's degree in CS"]
    ) == 100.0
    
    # Matching higher level
    assert engine.calculate_education_match(
        candidate_education=["Master's degree in CS"],
        required_education=["Bachelor's degree in CS"]
    ) == 100.0
    
    # Matching lower level
    assert engine.calculate_education_match(
        candidate_education=["B.Tech in Computer Science"],
        required_education=["Master's degree in CS"]
    ) == 70.0


# --- Final Score calculation ---
def test_final_score():
    engine = ScoringEngine()
    final = engine.calculate_final_score(100.0, 100.0, 100.0, 100.0)
    assert final == 100.0
    
    weighted = engine.calculate_final_score(80.0, 100.0, 70.0, 100.0)
    # 80 * 0.40 (32) + 100 * 0.25 (25) + 70 * 0.25 (17.5) + 100 * 0.10 (10) = 84.5
    assert weighted == 84.5


# --- Exporters Tests ---
def test_exporters(tmp_path):
    job = JobData(job_title="AI Engineer", required_years_experience=2.0)
    candidates = [{
        "name": "Rahul",
        "file": "rahul.txt",
        "final_score": 85.0,
        "skill_score": 80.0,
        "experience_score": 100.0,
        "semantic_score": 80.0,
        "education_score": 100.0,
        "matched_required_skills": ["Python"],
        "missing_required_skills": [],
        "matched_preferred_skills": [],
        "missing_preferred_skills": [],
        "analysis": CandidateAnalysis(
            matched_required_skills=["Python"],
            overall_assessment="Good candidate."
        )
    }]
    
    json_path = tmp_path / "ranked.json"
    csv_path = tmp_path / "ranked.csv"
    
    export_to_json(job, candidates, str(json_path))
    export_to_csv(job, candidates, str(csv_path))
    
    assert json_path.exists()
    assert csv_path.exists()
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["job"]["title"] == "AI Engineer"
        assert len(data["candidates"]) == 1
        assert data["candidates"][0]["candidate_name"] == "Rahul"


# --- Mock Integration Test ---
@patch.dict("os.environ", {"GEMINI_API_KEY": "mock_key"})
@patch("app.llm.gemini_service.genai.Client")
@patch("app.embeddings.embedding_service.SentenceTransformer")
def test_integration_pipeline(mock_transformer, mock_client_class, tmp_path):
    import numpy as np
    mock_model = MagicMock()
    
    def encode_side_effect(text_or_texts, **kwargs):
        if isinstance(text_or_texts, list):
            return np.zeros((len(text_or_texts), 384), dtype=np.float32)
        return np.zeros((384,), dtype=np.float32)
        
    mock_model.encode.side_effect = encode_side_effect
    mock_transformer.return_value = mock_model
    
    # We will mock the GeminiService calls in the agent
    agent = ResumeScreeningAgent()
    
    # Create test folders & files
    jd_file = tmp_path / "jd.txt"
    jd_file.write_text("Looking for an AI Engineer with Python and Machine Learning. 2+ years experience.", encoding="utf-8")
    
    resumes_dir = tmp_path / "resumes"
    resumes_dir.mkdir()
    (resumes_dir / "arjun.txt").write_text("Arjun, Python developer, 3 years experience. B.S. CS.", encoding="utf-8")
    
    # Mock GeminiService methods directly
    mock_job_data = JobData(
        job_title="AI Engineer",
        required_skills=["Python", "Machine Learning"],
        required_years_experience=2.0,
        education_requirements=["Bachelor's degree in CS"]
    )
    mock_resume_data = ResumeData(
        name="Arjun",
        skills=["Python", "Machine Learning"],
        total_years_experience=3.0,
        education=[Education(degree="B.S. CS")]
    )
    mock_analysis = CandidateAnalysis(
        strengths=["Strong programming skills"],
        gaps=[],
        overall_assessment="Excellent match."
    )
    
    agent.llm_service.extract_job_data = MagicMock(return_value=mock_job_data)
    agent.llm_service.extract_resume_data = MagicMock(return_value=mock_resume_data)
    agent.llm_service.analyze_candidate = MagicMock(return_value=mock_analysis)
    
    # Run pipeline
    job_data, candidates = agent.screen_resumes(
        job_description_path=str(jd_file),
        resume_directory=str(resumes_dir),
        top_k=1
    )
    
    assert job_data.job_title == "AI Engineer"
    assert len(candidates) == 1
    assert candidates[0]["name"] == "Arjun"
    assert candidates[0]["final_score"] > 0.0
