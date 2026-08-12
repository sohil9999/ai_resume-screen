import os
import shutil
import json
import logging
import streamlit as st
from pathlib import Path
from app.resume_screening_agent import ResumeScreeningAgent

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Premium Styling
st.set_page_config(
    page_title="AI Resume Screening Agent",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for glassmorphism, modern typography and cards
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4f46e5, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        text-align: center;
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #6b7280;
        margin-bottom: 2.5rem;
        text-align: center;
        font-weight: 400;
    }
    
    .card {
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    .badge {
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        margin: 0.2rem;
    }
    
    .badge-success {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .badge-danger {
        background-color: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    
    .badge-info {
        background-color: rgba(59, 130, 246, 0.15);
        color: #3b82f6;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #3b82f6;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-title">AI Resume Screening Agent</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Intelligent resume ranking using Gemini + Sentence Transformers + FAISS</p>', unsafe_allow_html=True)

# Check for API Key in env
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.warning("⚠️ `GEMINI_API_KEY` is not set in your environment or .env file. The agent will only work if cached data exists, or if the key is provided.")

# Create temporary folders
TEMP_DIR = Path("temp_screening")
TEMP_RESUMES_DIR = TEMP_DIR / "resumes"
TEMP_DIR.mkdir(exist_ok=True)
TEMP_RESUMES_DIR.mkdir(exist_ok=True)

# Main Grid
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📝 Job Description")
    
    jd_upload = st.file_uploader("Upload Job Description (TXT)", type=["txt"])
    jd_text = st.text_area("Or Paste Job Description Text", height=250)
    
    # Resolve JD text
    final_jd_content = ""
    if jd_upload is not None:
        try:
            final_jd_content = jd_upload.read().decode("utf-8")
            st.info("Uploaded Job Description loaded successfully!")
        except Exception as e:
            st.error(f"Error reading Job Description: {e}")
    else:
        final_jd_content = jd_text

with col2:
    st.subheader("📄 Upload Candidate Resumes")
    resume_files = st.file_uploader(
        "Select multiple Resumes (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    
    st.subheader("⚙️ Settings")
    top_k = st.number_input("Top K Candidates to retrieve", min_value=1, max_value=20, value=5)

st.markdown("---")

if st.button("🚀 Screen Resumes", use_container_width=True):
    if not final_jd_content.strip():
        st.error("Please enter or upload a Job Description.")
    elif not resume_files:
        st.error("Please upload at least one candidate resume.")
    else:
        # Prepare file directory and run
        try:
            # Clean old temp contents
            if TEMP_RESUMES_DIR.exists():
                shutil.rmtree(TEMP_RESUMES_DIR)
            TEMP_RESUMES_DIR.mkdir(parents=True, exist_ok=True)
            
            # Save JD
            jd_path = TEMP_DIR / "job_description.txt"
            with open(jd_path, "w", encoding="utf-8") as f:
                f.write(final_jd_content)
                
            # Save Resumes
            for uploaded_file in resume_files:
                dest_path = TEMP_RESUMES_DIR / uploaded_file.name
                with open(dest_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            
            # Agent processing with step-by-step progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Instantiate agent
            agent = ResumeScreeningAgent()
            
            # We run the agent, but update the progress bar at the start of screening
            status_text.info("🚀 Reading and understanding job description, processing resumes...")
            progress_bar.progress(30)
            
            # Run the agent
            job_data, ranked_candidates = agent.screen_resumes(
                job_description_path=str(jd_path),
                resume_directory=str(TEMP_RESUMES_DIR),
                top_k=top_k
            )
            
            progress_bar.progress(100)
            status_text.success("✨ Screening Complete!")
            
            # Display stats
            st.markdown("## 📊 Summary of Results")
            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("Job Title", job_data.job_title or "N/A")
            metric_col2.metric("Screened Candidates", len(ranked_candidates))
            
            # Display download buttons side-by-side
            dl_col1, dl_col2 = st.columns(2)
            
            json_file = Path("outputs/ranked_candidates.json")
            csv_file = Path("outputs/ranked_candidates.csv")
            
            if json_file.exists():
                with open(json_file, "r", encoding="utf-8") as f:
                    json_bytes = f.read()
                dl_col1.download_button(
                    label="📥 Download JSON Results",
                    data=json_bytes,
                    file_name="ranked_candidates.json",
                    mime="application/json",
                    use_container_width=True
                )
                
            if csv_file.exists():
                with open(csv_file, "rb") as f:
                    csv_bytes = f.read()
                dl_col2.download_button(
                    label="📥 Download CSV Shortlist",
                    data=csv_bytes,
                    file_name="ranked_candidates.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            # Display candidate details
            st.markdown("## 🏆 Ranked Candidates Shortlist")
            
            for idx, candidate in enumerate(ranked_candidates, start=1):
                analysis = candidate.get("analysis")
                analysis_dict = {}
                if hasattr(analysis, "model_dump"):
                    analysis_dict = analysis.model_dump()
                elif isinstance(analysis, dict):
                    analysis_dict = analysis
                
                with st.expander(f"🏅 **Rank #{idx}**: {candidate['name']} — **Score: {candidate['final_score']:.2f}%** ({candidate['file']})"):
                    # Score details row
                    sc1, sc2, sc3, sc4 = st.columns(4)
                    with sc1:
                        st.markdown(f'<div class="metric-label">Skills (40%)</div><div class="metric-value">{candidate["skill_score"]:.1f}%</div>', unsafe_allow_html=True)
                    with sc2:
                        st.markdown(f'<div class="metric-label">Experience (25%)</div><div class="metric-value">{candidate["experience_score"]:.1f}%</div>', unsafe_allow_html=True)
                    with sc3:
                        st.markdown(f'<div class="metric-label">Semantic Match (25%)</div><div class="metric-value">{candidate["semantic_score"]:.1f}%</div>', unsafe_allow_html=True)
                    with sc4:
                        st.markdown(f'<div class="metric-label">Education (10%)</div><div class="metric-value">{candidate["education_score"]:.1f}%</div>', unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Skills match columns
                    sk_col1, sk_col2 = st.columns(2)
                    with sk_col1:
                        st.write("**Required Skills:**")
                        for s in candidate.get("matched_required_skills", []):
                            st.markdown(f'<span class="badge badge-success">✓ {s}</span>', unsafe_allow_html=True)
                        for s in candidate.get("missing_required_skills", []):
                            st.markdown(f'<span class="badge badge-danger">✗ {s}</span>', unsafe_allow_html=True)
                            
                    with sk_col2:
                        st.write("**Preferred Skills:**")
                        for s in candidate.get("matched_preferred_skills", []):
                            st.markdown(f'<span class="badge badge-info">✓ {s}</span>', unsafe_allow_html=True)
                        for s in candidate.get("missing_preferred_skills", []):
                            st.markdown(f'<span class="badge badge-danger">✗ {s}</span>', unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    
                    # Strengths and Gaps
                    st.write("**Strengths:**")
                    for strength in analysis_dict.get("strengths", []):
                        st.markdown(f"- {strength}")
                        
                    st.write("**Gaps:**")
                    if analysis_dict.get("gaps"):
                        for gap in analysis_dict.get("gaps", []):
                            st.markdown(f"- {gap}")
                    else:
                        st.markdown("_No significant gaps identified._")
                        
                    st.write("**Overall Assessment:**")
                    st.write(analysis_dict.get("overall_assessment", "N/A"))
                    
        except Exception as e:
            logger.exception("Error during screening:")
            st.error(f"❌ An error occurred during screening: {e}")
        finally:
            # Clean up temp directory
            try:
                if TEMP_DIR.exists():
                    shutil.rmtree(TEMP_DIR)
            except Exception as ex:
                logger.warning(f"Failed to delete temp files: {ex}")
