
# AI Resume Builder and ATS Score Checker

## Project Overview

The AI Resume Builder and ATS Score Checker is a machine-learning-based web application developed using Python and Streamlit.

It allows users to create professional resumes, upload existing resumes, compare resumes with job descriptions, calculate semantic similarity, identify matching and missing keywords, and perform skill gap analysis.

## Objectives

- Build and download professional resumes.
- Analyze resume relevance against job descriptions.
- Apply a pretrained machine learning model.
- Identify matching and missing keywords.
- Detect skill gaps.
- Generate downloadable ATS analysis reports.

## Technologies Used

- Python
- Streamlit
- Sentence Transformers
- Scikit-learn
- PyPDF
- python-docx
- ReportLab

## Machine Learning Model

The project uses the pretrained model:

sentence-transformers/all-MiniLM-L6-v2

The model converts resume text and job description text into numerical embeddings.

Cosine similarity is used to calculate semantic similarity between the two embeddings.

## Application Features

1. Resume Builder
2. PDF Resume Generation
3. PDF, DOCX and TXT Resume Upload
4. ML-Based Semantic Similarity
5. Keyword Matching
6. Skill Gap Analysis
7. Combined ATS Project Score
8. PDF and TXT Analysis Reports
9. Analysis History
10. CSV Export

## Scoring Formula

Combined Score = (Semantic Similarity × 0.60) + (Keyword Matching × 0.40)

This is an experimental project formula, not an official ATS scoring method.

## Project Structure

ai-resume-builder/
    app.py
    streamlit_app.py
    ml_model.py
    requirements.txt
    README.md
    templates/
    static/

## Installation

1. Clone or download the project.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Start the application:

   streamlit run streamlit_app.py

## Machine Learning Inference

The pretrained Sentence Transformer model generates embeddings for the resume and job description.

Cosine similarity measures the semantic relationship between these embeddings.

## Limitations

- Scanned image-based PDFs are not supported without OCR.
- Skill-gap analysis uses a predefined list of skills.
- Keyword matching is rule-based.
- Analysis history is stored in the current Streamlit session.
- The combined score is experimental and not a hiring prediction.

## Conclusion

This project demonstrates how machine learning inference and text processing can be integrated into a web application to support resume creation and job-description analysis.
