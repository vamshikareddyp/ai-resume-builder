from dotenv import load_dotenv
import os
import math
from functools import lru_cache

import cohere
load_dotenv()
print("Cohere API Key Loaded:",
      bool(os.getenv("COHERE_API_KEY")))
MODEL_NAME = "embed-english-v3.0"


@lru_cache(maxsize=1)
def get_client():
    """Create a reusable Cohere API client."""

    api_key = os.getenv("COHERE_API_KEY")

    # Read from Streamlit Cloud secrets if environment variable is absent
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("COHERE_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        raise RuntimeError(
            "COHERE_API_KEY is missing. "
            "Configure it in your environment or Streamlit secrets."
        )

    return cohere.ClientV2(api_key=api_key)

def calculate_cosine_similarity(vector_a, vector_b):
    """Calculate cosine similarity between two embeddings."""

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("The model returned an empty embedding.")

    return dot_product / (magnitude_a * magnitude_b)


def analyze_similarity(resume_text, job_description):
    """Compare resume and job description using Cohere embeddings."""

    if not resume_text or not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    client = get_client()

    try:
        response = client.embed(
            texts=[
                resume_text[:5000],
                job_description[:5000]
            ],
            model=MODEL_NAME,
            input_type="classification",
            embedding_types=["float"],
            truncate="END"
        )

        embeddings = response.embeddings.float

        if len(embeddings) != 2:
            raise RuntimeError(
                "Cohere did not return two embeddings."
            )

        similarity = calculate_cosine_similarity(
            embeddings[0],
            embeddings[1]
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
            "Cohere ML inference failed. "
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
    print("Semantic Similarity Score:",
          result["similarity_score"], "%")
    print("Similarity Value:", result["similarity_value"])
    print("Model Used:", result["model_name"])
    print("=========================================")
