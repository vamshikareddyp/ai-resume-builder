
# AI Resume Builder and ATS Checker

An AI-assisted resume creation and job-description analysis application built with Python.

The project combines resume generation, document text extraction, keyword matching, skill-gap analysis, and semantic similarity to help users review how their resumes relate to job descriptions.

## Features

- Resume creation through a web interface
- PDF resume generation
- PDF, DOCX, and TXT resume text extraction
- Job-description analysis
- Keyword matching
- Missing-keyword identification
- Skill-gap analysis
- Semantic similarity using Cohere embeddings
- Downloadable analysis reports
- Analysis history during the application session
- CSV export


## Screenshots

### Application Home
![Resume Builder Home](screenshots/home.png)

### Resume and Job Description Analysis
![Resume Analysis](screenshots/resume-analysis.png)

### Analysis Report
![Analysis Report](screenshots/analysis-report.png)

### Application Running
![Terminal Output](screenshots/terminal.png)

## Technology Stack

- Python
- Streamlit
- Flask
- Cohere API
- Cohere Embed English v3
- PyPDF
- python-docx
- ReportLab

## How It Works

1. The user creates a resume or uploads an existing document.
2. The application extracts readable text from the uploaded file.
3. The user provides a job description.
4. The application identifies matching and missing keywords.
5. A Cohere embedding model generates text embeddings.
6. Cosine similarity is used to estimate semantic similarity.
7. The application displays the analysis and provides report downloads.

## Project Structure

```text
ai-resume-builder/
├── app.py
├── streamlit_app.py
├── ml_model.py
├── requirements.txt
├── templates/
├── static/
└── README.md
```

## Setup

1. Install Python.
2. Clone or download the repository.
3. Open a terminal in the project folder.
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Set your Cohere API key as an environment variable.

Windows PowerShell:

```powershell
$env:COHERE_API_KEY="your_cohere_api_key"
```

6. Run the Streamlit application:

```bash
streamlit run streamlit_app.py
```

7. Open the local URL displayed in the terminal.

## Machine Learning Approach

The application uses Cohere's `embed-english-v3.0` model to generate embeddings for resume text and job-description text.

Cosine similarity is calculated between the embeddings to estimate semantic similarity.

Keyword matching and skill comparison are also used to provide additional information.

## Limitations

- The similarity score is an experimental indicator, not an official ATS score.
- Keyword matching may not recognise every equivalent skill or phrase.
- Scanned image-only PDFs may require OCR.
- The quality of the analysis depends on the uploaded text and job description.
- A high score does not guarantee selection for a job.

## Future Improvements

- More resume templates
- Improved document formatting
- OCR support for scanned documents
- More detailed skill recommendations
- User accounts and saved resume history
- Additional language support

## Project Information

Student project demonstrating document processing, web application development, and machine-learning-based text similarity.
