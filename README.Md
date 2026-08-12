# AI Resume Screening Agent

A professional, end-to-end recruitment screening system that parses multiple resumes (PDF, DOCX, TXT), extracts structured profiles using Gemini, indexes and retrieves candidates semantically with FAISS, ranks them using a deterministic multi-factor Python scoring model, and provides candidate-level reasoning with a beautiful Streamlit UI.

---

## Architecture Overview

The pipeline leverages a hybrid search and deterministic ranking pattern:

```mermaid
graph TD
    JD[Job Description] --> ParserJD[Text Parser]
    ParserJD --> GeminiJD[Gemini Extraction]
    GeminiJD --> JobData[JobData JSON]

    Resumes[Multiple Resumes PDF/DOCX/TXT] --> ParserRes[Resume Parsers]
    ParserRes --> GeminiRes[Gemini Profile Extraction]
    GeminiRes --> ResumeData[ResumeData JSON]

    ResumeData --> EmbGen[Sentence Transformers]
    EmbGen --> Embeddings[Semantic Embeddings]
    Embeddings --> FAISS[FAISS Vector Store]

    JobData --> EmbGenJD[Sentence Transformers]
    EmbGenJD --> JDEmb[Job Embedding]
    JDEmb --> FAISS

    FAISS --> Retrieval[Top K Semantic Candidates]
    Retrieval --> Scoring[Python Scoring Engine]
    JobData --> Scoring
    ResumeData --> Scoring

    Scoring --> Ranking[Deterministic Ranking]
    Ranking --> GeminiReasoning[Gemini Candidate Reasoning]
    GeminiReasoning --> FinalResults[JSON & CSV Export]
    FinalResults --> WebUI[Streamlit Dashboard]
```

---

## Key Features

1. **Multi-Format Parsing**: Supports `.pdf` (using PyMuPDF), `.docx` (using python-docx), and `.txt` files.
2. **LLM Extraction**: Uses `gemini-2.5-flash` to extract structured profiles for job descriptions, candidate experience, skills, and education.
3. **Double Caching System**: Implements a persistent, content-based local cache (`data/cache/`) using SHA-256 hashes to prevent redundant Gemini API requests.
4. **FAISS Semantic Retrieval**: Generates embeddings using `all-MiniLM-L6-v2` and retrieves candidate resumes semantically.
5. **Deterministic Python Scoring**: Compiles candidate ranking using weighted factors:
   - **Skills Score (40%)**: Required skills carry 80% weight; preferred skills carry 20%. Includes robust case-insensitive normalizations and synonyms (e.g. `NLP` -> `natural language processing`, `sklearn` -> `scikit-learn`).
   - **Experience Score (25%)**: Scales proportionally up to the required threshold.
   - **Semantic Score (25%)**: Uses FAISS vector similarity.
   - **Education Score (10%)**: Compares degree levels (e.g. Master's >= Bachelor's) and majors (e.g. computer science engineering).
6. **Gemini Reasoning**: Explains strengths, gaps, and overall assessments for candidates without inventing qualifications.
7. **Streamlit UI**: Premium dark-mode dashboard with real-time status tracker, cards, progress bars, and exports.

---

## Project Structure

```
resume-screening-agent/
│
├── app/
│   ├── __init__.py
│   ├── cache_service.py              # SHA-256 persistent cache
│   ├── resume_screening_agent.py     # Main screening pipeline
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   └── gemini_service.py         # Gemini API Integration
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py                # Pydantic schemas (JobData, ResumeData, etc.)
│   │
│   ├── parser/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py             # PyMuPDF extractor (warning-free)
│   │   ├── docx_parser.py            # DOCX parser
│   │   └── text_parser.py            # TXT parser
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_service.py      # Sentence Transformers embedding generator
│   │
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── faiss_store.py            # FAISS vector database wrapper
│   │
│   └── exporters/
│       ├── __init__.py
│       └── result_exporter.py        # CSV/JSON Excel-compatible export logic
│
├── data/
│   ├── resumes/                      # Candidate resumes directory
│   ├── job_descriptions/             # Job description text files
│   └── cache/                        # Local cache storage folder
│
├── outputs/                          # Exported JSON and CSV rank sheets
├── tests/
│   └── test_components.py            # Pytest unit and integration test suite
│
├── app.py                            # Streamlit web application
├── test_agent.py                     # CLI manual pipeline test
├── Requirements.txt                  # Python dependencies
├── .env                              # API Key configuration
└── .gitignore                        # Git ignore patterns
```

---

## Installation & Setup

1. **Clone the repository** and navigate to the project directory:
   ```bash
   cd resume-screening-agent
   ```

2. **Initialize and activate virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup API Key**:
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

---

## Running the Application

### Running the Streamlit Dashboard
```bash
streamlit run app.py
```
Upload your Job Description and Resumes, adjust the candidate quantity, and click **Screen Resumes**. Results will render in cards and be exportable immediately.

### Running CLI Pipeline
```bash
python test_agent.py
```

### Running Tests
Execute unit and mock-integration tests:
```bash
python -m pytest tests/
```

---

## Limitations & Future Scope
- **Offline Mode**: Currently requires a internet connection to download sentence-transformers models initially.
- **Multilingual Support**: Primary matching operates in English. Future upgrades will include translation pre-parsing.
