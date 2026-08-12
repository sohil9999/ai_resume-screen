import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any

from app.parser.pdf_parser import extract_text_from_pdf
from app.parser.docx_parser import extract_text_from_docx
from app.parser.text_parser import extract_text_from_txt

from app.llm.gemini_service import GeminiService
from app.embeddings.embedding_service import EmbeddingService
from app.vectorstore.faiss_store import FAISSStore
from app.scoring.scoring_engine import ScoringEngine
from app.exporters.result_exporter import export_to_json, export_to_csv
from app.models.schemas import JobData, ResumeData

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class ResumeScreeningAgent:

    def __init__(self):
        self.llm_service = GeminiService()
        self.embedding_service = EmbeddingService()
        self.scoring_engine = ScoringEngine()

    def read_resume(self, file_path: str) -> str:
        path = Path(file_path)
        extension = path.suffix.lower()

        try:
            if extension == ".pdf":
                return extract_text_from_pdf(file_path)
            if extension == ".docx":
                return extract_text_from_docx(file_path)
            if extension == ".txt":
                return extract_text_from_txt(file_path)
        except Exception as e:
            logger.error(f"Parsing failure for file {file_path}: {e}")
            raise ValueError(f"Failed to parse resume {file_path}: {e}")

        raise ValueError(f"Unsupported resume format: {extension}")

    def create_resume_embedding_text(self, resume_data: ResumeData) -> str:
        skills = ", ".join(resume_data.skills)
        experience_text = ""
        for experience in resume_data.experience:
            experience_text += (
                f"Role: {experience.role}\n"
                f"Company: {experience.company}\n"
                f"Years: {experience.years}\n"
                f"Description: {experience.description}\n"
            )

        education_text = ""
        for education in resume_data.education:
            education_text += (
                f"Degree: {education.degree}\n"
                f"Institution: {education.institution}\n"
                f"Year: {education.year}\n"
            )

        return f"""
Candidate Name:
{resume_data.name}

Skills:
{skills}

Total Years Experience:
{resume_data.total_years_experience}

Experience:
{experience_text}

Education:
{education_text}

Summary:
{resume_data.summary}
"""

    def create_job_embedding_text(self, job_data: JobData) -> str:
        required_skills = ", ".join(job_data.required_skills)
        preferred_skills = ", ".join(job_data.preferred_skills)
        responsibilities = "\n".join(job_data.responsibilities)
        education = ", ".join(job_data.education_requirements)

        return f"""
Job Title:
{job_data.job_title}

Required Skills:
{required_skills}

Preferred Skills:
{preferred_skills}

Required Years of Experience:
{job_data.required_years_experience}

Education Requirements:
{education}

Responsibilities:
{responsibilities}

Summary:
{job_data.summary}
"""

    def screen_resumes(
        self,
        job_description_path: str,
        resume_directory: str,
        top_k: int = 10
    ) -> Tuple[JobData, List[Dict[str, Any]]]:

        logger.info("Starting AI Resume Screening Pipeline")

        # 1. Read JD
        logger.info(f"Reading Job Description from {job_description_path}")
        try:
            job_description = extract_text_from_txt(job_description_path)
        except Exception as e:
            logger.error(f"Parsing failure for job description: {e}")
            raise ValueError(f"Failed to read Job Description: {e}")

        if not job_description.strip():
            logger.error("Job Description is empty.")
            raise ValueError("Job Description is empty.")

        # 2. Analyze JD
        logger.info("Extracting Job Description data via Gemini")
        try:
            job_data = self.llm_service.extract_job_data(job_description)
        except Exception as e:
            logger.error(f"API failure during Job Description extraction: {e}")
            raise RuntimeError(f"Failed to extract Job Description details: {e}")

        logger.info(f"Extracted Job Title: {job_data.job_title}")
        logger.info(f"Required Experience: {job_data.required_years_experience} years")

        # 3. Process resumes
        logger.info(f"Processing resumes in directory: {resume_directory}")
        resume_directory_path = Path(resume_directory)
        resume_files = []
        for extension in [".pdf", ".docx", ".txt"]:
            resume_files.extend(resume_directory_path.glob(f"*{extension}"))

        if not resume_files:
            logger.error(f"No resume files found in {resume_directory}")
            raise ValueError("No supported resume files found.")

        candidates = []
        for resume_file in resume_files:
            logger.info(f"Processing resume: {resume_file.name}")
            try:
                resume_text = self.read_resume(str(resume_file))
            except Exception as e:
                logger.error(f"Failed to read resume {resume_file.name}: {e}")
                continue

            if not resume_text.strip():
                logger.warning(f"Empty resume encountered: {resume_file.name}")
                continue

            try:
                resume_data = self.llm_service.extract_resume_data(resume_text)
            except Exception as e:
                logger.error(f"API failure during resume extraction for {resume_file.name}: {e}")
                continue

            logger.info(f"Extracted candidate: {resume_data.name}")
            logger.info(f"Total Experience: {resume_data.total_years_experience} years")

            embedding_text = self.create_resume_embedding_text(resume_data)

            candidates.append({
                "file": resume_file.name,
                "resume_data": resume_data,
                "embedding_text": embedding_text
            })

        if not candidates:
            logger.error("No valid/readable candidates processed.")
            raise ValueError("No readable resumes found.")

        # 4. Generate embeddings
        logger.info("Generating semantic embeddings")
        job_embedding_text = self.create_job_embedding_text(job_data)
        try:
            job_embedding = self.embedding_service.generate_embedding(job_embedding_text)
            resume_embedding_texts = [c["embedding_text"] for c in candidates]
            resume_embeddings = self.embedding_service.generate_embeddings(resume_embedding_texts)
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            raise RuntimeError(f"Failed to generate embeddings: {e}")

        # 5. FAISS retrieval
        logger.info("Searching candidates with FAISS")
        try:
            dimension = resume_embeddings.shape[1]
            faiss_store = FAISSStore(dimension)
            metadata = [{"file": c["file"], "resume_data": c["resume_data"]} for c in candidates]
            faiss_store.add_embeddings(resume_embeddings, metadata)
            results = faiss_store.search(job_embedding, top_k=min(top_k, len(candidates)))
        except Exception as e:
            logger.error(f"FAISS error: {e}")
            raise RuntimeError(f"FAISS vector store operation failed: {e}")

        # 6. Score candidates
        logger.info("Calculating candidate scores deterministically")
        ranked_candidates = []
        for result in results:
            resume_data = result["metadata"]["resume_data"]
            
            semantic_score = self.scoring_engine.calculate_semantic_score(result["score"])
            experience_score = self.scoring_engine.calculate_experience_match(
                resume_data.total_years_experience,
                job_data.required_years_experience
            )
            
            # Using our improved detailed skill matching method
            skill_score, matched_req, missing_req, matched_pref, missing_pref = (
                self.scoring_engine.get_skill_match_details(
                    resume_data.skills,
                    job_data.required_skills,
                    job_data.preferred_skills
                )
            )

            candidate_education = [edu.degree for edu in resume_data.education]
            education_score = self.scoring_engine.calculate_education_match(
                candidate_education,
                job_data.education_requirements
            )

            final_score = self.scoring_engine.calculate_final_score(
                skill_score,
                experience_score,
                semantic_score,
                education_score
            )

            ranked_candidates.append({
                "name": resume_data.name,
                "file": result["metadata"]["file"],
                "skill_score": skill_score,
                "experience_score": experience_score,
                "semantic_score": semantic_score,
                "education_score": education_score,
                "final_score": final_score,
                "resume_data": resume_data,
                "matched_required_skills": matched_req,
                "missing_required_skills": missing_req,
                "matched_preferred_skills": matched_pref,
                "missing_preferred_skills": missing_pref
            })

        # Sort candidates
        ranked_candidates.sort(key=lambda c: c["final_score"], reverse=True)

        # 7. Generate Gemini reasoning
        logger.info("Generating candidate reasoning via Gemini")
        for candidate in ranked_candidates:
            try:
                analysis = self.llm_service.analyze_candidate(
                    job_data,
                    candidate["resume_data"]
                )
                
                # Overlay deterministic skill lists computed in python to guarantee 100% accuracy
                analysis.matched_required_skills = candidate["matched_required_skills"]
                analysis.missing_required_skills = candidate["missing_required_skills"]
                analysis.matched_preferred_skills = candidate["matched_preferred_skills"]
                analysis.missing_preferred_skills = candidate["missing_preferred_skills"]
                
                candidate["analysis"] = analysis
            except Exception as e:
                logger.error(f"API failure during candidate analysis for {candidate['name']}: {e}")
                # Fallback empty analysis
                candidate["analysis"] = {
                    "matched_required_skills": candidate["matched_required_skills"],
                    "missing_required_skills": candidate["missing_required_skills"],
                    "matched_preferred_skills": candidate["matched_preferred_skills"],
                    "missing_preferred_skills": candidate["missing_preferred_skills"],
                    "strengths": ["Failed to generate analysis due to API failure."],
                    "gaps": [],
                    "overall_assessment": "Analysis generation failed."
                }

        # 8. Export results to JSON and CSV
        logger.info("Exporting results to JSON and CSV")
        try:
            export_to_json(job_data, ranked_candidates, "outputs/ranked_candidates.json")
            export_to_csv(job_data, ranked_candidates, "outputs/ranked_candidates.csv")
            logger.info("Exports completed successfully.")
        except Exception as e:
            logger.error(f"Export failure: {e}")

        return job_data, ranked_candidates