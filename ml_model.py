
import os
import math
from functools import lru_cache

from huggingface_hub import InferenceClient

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_client():
    """Create one reusable Hugging Face inference client."""

    token = os.getenv("HF_TOKEN")

    if not token:
        raise RuntimeError(
            "HF_TOKEN is missing. Add it to your environment variables."
        )

    return InferenceClient(
        token=token,
        provider="auto"
    )


def calculate_cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two embedding vectors."""

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("The model returned an empty embedding.")

    return dot_product / (magnitude_a * magnitude_b)


def analyze_similarity(resume_text, job_description):
    """Compare resume and job description using hosted ML inference."""

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    client = get_client()

    try:
        embeddings = client.feature_extraction(
            text=[
                resume_text[:12000],
                job_description[:12000]
            ],
            model=MODEL_NAME
        )

        # Convert NumPy output into ordinary Python lists.
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()

        if len(embeddings) != 2:
            raise RuntimeError(
                "The inference service did not return two embeddings."
            )

        vector_a = embeddings[0]
        vector_b = embeddings[1]

        similarity = calculate_cosine_similarity(
            vector_a,
            vector_b
        )

        similarity = max(-1.0, min(1.0, float(similarity)))

        similarity_score = round(
            max(0.0, similarity) * 100,
            2
        )

        return {
            "similarity_score": similarity_score,
            "similarity_value": round(similarity, 4),
            "model_name": MODEL_NAME
        }

    except Exception as exc:
        raise RuntimeError(
            "Hugging Face ML inference failed. "
            f"Details: {type(exc).__name__}: {exc}"
        ) from exc


if __name__ == "__main__":

    resume = """
    I have experience in Python programming,
    Flask web development, HTML, CSS and SQL.
    I developed web applications and database projects.
    """

    job_description = """
    We are looking for a Python developer with
    experience in web application development,
    backend programming and database management.
    """

    result = analyze_similarity(resume, job_description)

    print("\n========== ML INFERENCE RESULT ==========")
    print("Semantic Similarity Score:", result["similarity_score"], "%")
    print("Similarity Value:", result["similarity_value"])
    print("Model Used:", result["model_name"])
    print("=========================================")
