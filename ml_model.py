
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from functools import lru_cache


# ==========================================
# AI RESUME BUILDER - ML INFERENCE MODULE
# ==========================================

# Load the pretrained model only once
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_model():
    """
    Load the pretrained Sentence Transformer model.
    The model is cached to avoid repeated loading.
    """
    print("Loading pretrained ML model...")

    model = SentenceTransformer(MODEL_NAME)

    print("ML model loaded successfully!")

    return model


def analyze_similarity(resume_text, job_description):
    """
    Compare resume and job description using
    semantic similarity and ML inference.
    """

    if not resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    # Load pretrained model
    model = load_model()

    # Convert text into numerical embeddings
    embeddings = model.encode(
        [resume_text, job_description],
        normalize_embeddings=True
    )

    # Calculate cosine similarity
    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]

    # Convert similarity into a percentage
    similarity_score = round(
        max(0, min(1, float(similarity))) * 100,
        2
    )

    return {
        "similarity_score": similarity_score,
        "similarity_value": round(float(similarity), 4),
        "model_name": MODEL_NAME
    }


# ==========================================
# TESTING THE ML MODEL
# ==========================================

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

    result = analyze_similarity(
        resume,
        job_description
    )

    print("\n========== ML INFERENCE RESULT ==========")

    print(
        "Semantic Similarity Score:",
        result["similarity_score"],
        "%"
    )

    print(
        "Similarity Value:",
        result["similarity_value"]
    )

    print(
        "Model Used:",
        result["model_name"]
    )

    print("=========================================")
