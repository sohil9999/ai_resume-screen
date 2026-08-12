from typing import Optional

def normalize_skill(skill: str) -> str:
    if not skill:
        return ""
    s = skill.lower().strip()
    # Remove dots, hyphens, and spaces to form a clean key for comparison
    key = s.replace(".", "").replace("-", "").replace(" ", "").replace("_", "")
    
    # Map common synonyms to a canonical form
    canonical_map = {
        "nlp": "nlp",
        "naturallanguageprocessing": "nlp",
        "genai": "generative ai",
        "generativeai": "generative ai",
        "sklearn": "scikit-learn",
        "scikitlearn": "scikit-learn",
        "js": "javascript",
        "javascript": "javascript",
        "reactjs": "react",
        "react": "react",
        "python": "python",
        "machinelearning": "machine learning",
        "ml": "machine learning",
    }
    
    if key in canonical_map:
        return canonical_map[key]
    return s

def parse_years(years) -> float:
    if years is None:
        return 0.0
    if isinstance(years, (int, float)):
        return float(years)
    s = str(years).lower().strip()
    if not s:
        return 0.0
    # Clean string e.g. "3+ years", "3.5 years"
    s = s.replace("years", "").replace("year", "").replace("+", "").strip()
    try:
        return float(s)
    except ValueError:
        return 0.0

def parse_education_string(edu_str: str):
    s = edu_str.lower().strip()
    
    # Determine level
    level = 0
    if any(w in s for w in ["phd", "ph.d", "doctorate", "doctor"]):
        level = 4  # PhD
    elif any(w in s for w in ["master", "m.s", "ms", "mtech", "m.tech", "me", "m.e", "mba", "postgraduate"]):
        level = 3  # Master
    elif any(w in s for w in ["bachelor", "b.s", "bs", "btech", "b.tech", "be", "b.e", "bsc", "b.sc", "undergraduate"]):
        level = 2  # Bachelor
    elif any(w in s for w in ["associate", "diploma"]):
        level = 1  # Associate
        
    # Determine major
    major = "other"
    if any(w in s for w in ["computer science", "cs"]):
        major = "computer_science"
    elif any(w in s for w in ["artificial intelligence", "ai", "machine learning", "ml"]):
        major = "artificial_intelligence"
    elif any(w in s for w in ["data science", "data analytics", "data analyst"]):
        major = "data_science"
    elif any(w in s for w in ["software engineering"]):
        major = "software_engineering"
    elif any(w in s for w in ["information technology", "it"]):
        major = "information_technology"
    elif any(w in s for w in ["computer engineering"]):
        major = "computer_engineering"
        
    return level, major


class ScoringEngine:

    def calculate_skill_match(
        self,
        candidate_skills: list[str],
        required_skills: list[str],
        preferred_skills: list[str]
    ) -> float:
        score, _, _, _, _ = self.get_skill_match_details(
            candidate_skills, required_skills, preferred_skills
        )
        return score

    def get_skill_match_details(
        self,
        candidate_skills: list[str],
        required_skills: list[str],
        preferred_skills: list[str]
    ):
        # Normalize candidate skills
        norm_candidate = {normalize_skill(s) for s in candidate_skills if s.strip()}
        
        matched_req = []
        missing_req = []
        for req in required_skills:
            if not req.strip():
                continue
            if normalize_skill(req) in norm_candidate:
                matched_req.append(req)
            else:
                missing_req.append(req)
                
        matched_pref = []
        missing_pref = []
        for pref in preferred_skills:
            if not pref.strip():
                continue
            if normalize_skill(pref) in norm_candidate:
                matched_pref.append(pref)
            else:
                missing_pref.append(pref)
                
        total_req = len(required_skills)
        total_pref = len(preferred_skills)
        
        if total_req > 0 and total_pref > 0:
            req_cov = len(matched_req) / total_req
            pref_cov = len(matched_pref) / total_pref
            score = (req_cov * 80.0) + (pref_cov * 20.0)
        elif total_req > 0:
            req_cov = len(matched_req) / total_req
            score = req_cov * 100.0
        elif total_pref > 0:
            pref_cov = len(matched_pref) / total_pref
            score = pref_cov * 100.0
        else:
            score = 100.0
            
        return score, matched_req, missing_req, matched_pref, missing_pref

    def calculate_experience_match(
        self,
        candidate_years: float,
        required_years: float
    ) -> float:
        cand_val = parse_years(candidate_years)
        req_val = parse_years(required_years)
        
        if req_val <= 0.0:
            return 100.0
        if cand_val >= req_val:
            return 100.0
        if cand_val <= 0.0:
            return 0.0
            
        return (cand_val / req_val) * 100.0

    def calculate_semantic_score(
        self,
        similarity_score: float
    ) -> float:
        return max(
            0.0,
            min(
                similarity_score * 100.0,
                100.0
            )
        )

    def calculate_education_match(
        self,
        candidate_education: list[str],
        required_education: list[str]
    ) -> float:
        # If no requirements listed, return 100
        if not required_education or not any(r.strip() for r in required_education):
            return 100.0
        if not candidate_education or not any(c.strip() for c in candidate_education):
            return 0.0
            
        parsed_reqs = [parse_education_string(r) for r in required_education if r.strip()]
        parsed_cands = [parse_education_string(c) for c in candidate_education if c.strip()]
        
        best_score = 0.0
        tech_majors = {
            "computer_science",
            "artificial_intelligence",
            "data_science",
            "software_engineering",
            "information_technology",
            "computer_engineering"
        }
        
        for req_level, req_major in parsed_reqs:
            for cand_level, cand_major in parsed_cands:
                # Perfect match (equal or higher level, exact major)
                if cand_level >= req_level and cand_major == req_major:
                    score = 100.0
                # Level is lower, but major matches
                elif cand_level < req_level and cand_major == req_major:
                    score = 70.0
                # Level matches, but major is related (both tech)
                elif cand_level >= req_level and cand_major in tech_majors and req_major in tech_majors:
                    score = 85.0
                # Lower level and related major
                elif cand_level < req_level and cand_major in tech_majors and req_major in tech_majors:
                    score = 50.0
                # Major is "other", but level matches
                elif cand_level >= req_level and (req_major == "other" or cand_major == "other"):
                    score = 50.0
                else:
                    score = 0.0
                    
                if score > best_score:
                    best_score = score
                    
        # Substring keyword check fallback
        if best_score == 0.0:
            cand_text = " ".join(candidate_education).lower()
            keywords = ["computer", "data", "science", "software", "information", "technology", "artificial", "intelligence", "math", "statistics"]
            for req in required_education:
                req_lower = req.lower()
                overlap = [w for w in keywords if w in cand_text and w in req_lower]
                if overlap:
                    best_score = max(best_score, 40.0)
                    
        return best_score

    def calculate_final_score(
        self,
        skill_score: float,
        experience_score: float,
        semantic_score: float,
        education_score: float
    ) -> float:
        final_score = (
            skill_score * 0.40
            + experience_score * 0.25
            + semantic_score * 0.25
            + education_score * 0.10
        )
        return round(final_score, 2)