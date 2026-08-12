import os
import json
import csv
from typing import List, Dict, Any
from app.models.schemas import JobData

def export_to_json(job_data: JobData, ranked_candidates: List[Dict[str, Any]], output_path: str = "outputs/ranked_candidates.json") -> None:
    """Export the job requirements and ranked candidate results to JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    data = {
        "job": {
            "title": job_data.job_title,
            "required_experience": job_data.required_years_experience,
            "required_skills": job_data.required_skills,
            "preferred_skills": job_data.preferred_skills
        },
        "candidates": []
    }
    
    for idx, cand in enumerate(ranked_candidates, start=1):
        analysis = cand.get("analysis")
        if hasattr(analysis, "model_dump"):
            analysis_dict = analysis.model_dump()
        elif isinstance(analysis, dict):
            analysis_dict = analysis
        else:
            analysis_dict = {}
            
        cand_entry = {
            "rank": idx,
            "candidate_name": cand.get("name", ""),
            "file_name": cand.get("file", ""),
            "final_score": float(cand.get("final_score", 0.0)),
            "skill_score": float(cand.get("skill_score", 0.0)),
            "experience_score": float(cand.get("experience_score", 0.0)),
            "semantic_score": float(cand.get("semantic_score", 0.0)),
            "education_score": float(cand.get("education_score", 0.0)),
            "matched_required_skills": analysis_dict.get("matched_required_skills", []),
            "missing_required_skills": analysis_dict.get("missing_required_skills", []),
            "matched_preferred_skills": analysis_dict.get("matched_preferred_skills", []),
            "missing_preferred_skills": analysis_dict.get("missing_preferred_skills", []),
            "strengths": analysis_dict.get("strengths", []),
            "gaps": analysis_dict.get("gaps", []),
            "overall_assessment": analysis_dict.get("overall_assessment", "")
        }
        data["candidates"].append(cand_entry)
        
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def export_to_csv(job_data: JobData, ranked_candidates: List[Dict[str, Any]], output_path: str = "outputs/ranked_candidates.csv") -> None:
    """Export the ranked candidate results to CSV. Uses UTF-8 with BOM for Excel compatibility."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    headers = [
        "Rank", "Candidate", "File", "Final Score", "Skill Score",
        "Experience Score", "Semantic Score", "Education Score",
        "Matched Required Skills", "Missing Required Skills",
        "Matched Preferred Skills", "Missing Preferred Skills",
        "Strengths", "Gaps", "Overall Assessment"
    ]
    
    rows = []
    for idx, cand in enumerate(ranked_candidates, start=1):
        analysis = cand.get("analysis")
        if hasattr(analysis, "model_dump"):
            analysis_dict = analysis.model_dump()
        elif isinstance(analysis, dict):
            analysis_dict = analysis
        else:
            analysis_dict = {}
            
        def join_list(lst):
            if not lst:
                return ""
            return "; ".join(lst)
            
        rows.append({
            "Rank": idx,
            "Candidate": cand.get("name", ""),
            "File": cand.get("file", ""),
            "Final Score": cand.get("final_score", 0.0),
            "Skill Score": cand.get("skill_score", 0.0),
            "Experience Score": cand.get("experience_score", 0.0),
            "Semantic Score": cand.get("semantic_score", 0.0),
            "Education Score": cand.get("education_score", 0.0),
            "Matched Required Skills": join_list(analysis_dict.get("matched_required_skills", [])),
            "Missing Required Skills": join_list(analysis_dict.get("missing_required_skills", [])),
            "Matched Preferred Skills": join_list(analysis_dict.get("matched_preferred_skills", [])),
            "Missing Preferred Skills": join_list(analysis_dict.get("missing_preferred_skills", [])),
            "Strengths": join_list(analysis_dict.get("strengths", [])),
            "Gaps": join_list(analysis_dict.get("gaps", [])),
            "Overall Assessment": analysis_dict.get("overall_assessment", "")
        })
        
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
