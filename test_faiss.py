from app.embeddings.embedding_service import EmbeddingService
from app.vectorstore.faiss_store import FAISSStore


def main():

    embedding_service = EmbeddingService()

    resumes = [
        """
        Python developer with 3 years of experience
        in machine learning, NLP, SQL and Docker.
        """,

        """
        Frontend developer with experience in
        React, JavaScript, CSS and HTML.
        """,

        """
        Machine learning engineer with experience
        in Python, NLP, deep learning and SQL.
        """
    ]

    metadata = [
        {
            "candidate_id": "candidate_001",
            "name": "Rahul"
        },
        {
            "candidate_id": "candidate_002",
            "name": "Priya"
        },
        {
            "candidate_id": "candidate_003",
            "name": "Arjun"
        }
    ]

    resume_embeddings = embedding_service.generate_embeddings(
        resumes
    )

    dimension = resume_embeddings.shape[1]

    faiss_store = FAISSStore(dimension)

    faiss_store.add_embeddings(
        resume_embeddings,
        metadata
    )

    job_description = """
    Looking for an AI Engineer with experience
    in Python, machine learning, NLP and SQL.
    """

    job_embedding = embedding_service.generate_embedding(
        job_description
    )

    results = faiss_store.search(
        job_embedding,
        top_k=3
    )

    print("\n===== FAISS RESULTS =====")

    for result in results:
        print(
            f"{result['metadata']['name']} "
            f"-> {result['score']:.4f}"
        )


if __name__ == "__main__":
    main()