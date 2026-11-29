
import streamlit as st
import re
import csv
from io import BytesIO, StringIO

from pypdf import PdfReader
from docx import Document

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit

from ml_model import analyze_similarity


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Resume Builder & ATS Checker",
    page_icon="📄",
    layout="wide"
)


# =====================================================
# 2. SESSION STATE
# =====================================================

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "resume_data" not in st.session_state:
    st.session_state.resume_data = None

if "latest_analysis" not in st.session_state:
    st.session_state.latest_analysis = None


# =====================================================
# 3. CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 38px;
        font-weight: 800;
        color: #243b64;
    }

    .subtitle {
        color: #64748b;
        font-size: 16px;
    }

    .section-title {
        color: #243b64;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        padding: 18px;
        border-radius: 12px;
    }

    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    div[data-testid="stSidebar"] {
        background-color: #eef3fb;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. RESUME TEXT EXTRACTION
# =====================================================

def extract_resume_text(uploaded_file):

    file_name = uploaded_file.name.lower()

    try:

        if file_name.endswith(".pdf"):

            pdf_reader = PdfReader(uploaded_file)

            text = ""

            for page in pdf_reader.pages:
                text += page.extract_text() or ""
                text += "\n"

            return text

        elif file_name.endswith(".docx"):

            document = Document(uploaded_file)

            text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

            return text

        elif file_name.endswith(".txt"):

            return uploaded_file.getvalue().decode(
                "utf-8",
                errors="replace"
            )

        return ""

    except Exception as error:

        st.error(f"Resume extraction failed: {error}")

        return ""


# =====================================================
# 5. RESUME PDF GENERATION
# =====================================================

def generate_resume_pdf(
    name,
    email,
    phone,
    education,
    skills,
    projects
):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4

    y = height - 60

    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(50, y, name[:60])

    y -= 30

    pdf.setFont("Helvetica", 10)

    pdf.drawString(50, y, f"Email: {email[:100]}")
    y -= 18

    pdf.drawString(50, y, f"Phone: {phone[:40]}")
    y -= 35

    def add_section(title, content):

        nonlocal y

        if y < 100:
            pdf.showPage()
            y = height - 60

        pdf.setFont("Helvetica-Bold", 13)
        pdf.drawString(50, y, title)

        y -= 22

        pdf.setFont("Helvetica", 10)

        lines = simpleSplit(
            content or "Not provided",
            "Helvetica",
            10,
            width - 100
        )

        for line in lines:

            if y < 60:
                pdf.showPage()
                y = height - 60
                pdf.setFont("Helvetica", 10)

            pdf.drawString(50, y, line)
            y -= 16

        y -= 18

    add_section("EDUCATION", education)
    add_section("SKILLS", skills)
    add_section("PROJECTS", projects)

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# 6. ATS REPORT PDF GENERATION
# =====================================================

def generate_ats_pdf(report_data):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer, pagesize=A4)

    width, height = A4

    y = height - 60

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(50, y, "ATS RESUME ANALYSIS REPORT")

    y -= 40

    pdf.setFont("Helvetica", 11)

    report_lines = [
        f"Resume: {report_data['resume_name']}",
        f"Date: {report_data['date']}",
        f"Semantic Similarity: {report_data['semantic_score']}%",
        f"Keyword Matching: {report_data['keyword_score']}%",
        f"Combined ATS Score: {report_data['final_score']}%",
        "",
        "MATCHED KEYWORDS:",
        ", ".join(report_data["matched_keywords"]) or "None",
        "",
        "MISSING KEYWORDS:",
        ", ".join(report_data["missing_keywords"]) or "None",
        "",
        "MATCHED SKILLS:",
        ", ".join(report_data["matched_skills"]) or "None",
        "",
        "MISSING SKILLS:",
        ", ".join(report_data["missing_skills"]) or "None",
        "",
        "RECOMMENDATIONS:",
        *report_data["suggestions"],
        "",
        "Note: This is an experimental project score, not an official ATS result."
    ]

    for item in report_lines:

        wrapped_lines = simpleSplit(
            str(item),
            "Helvetica",
            10,
            width - 100
        )

        for line in wrapped_lines:

            if y < 60:
                pdf.showPage()
                y = height - 60
                pdf.setFont("Helvetica", 10)

            pdf.drawString(50, y, line)
            y -= 17

    pdf.save()

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# 7. KEYWORD ANALYSIS
# =====================================================

COMMON_WORDS = {
    "the", "and", "for", "with", "you", "are",
    "this", "that", "from", "your", "have", "will",
    "our", "who", "has", "was", "were", "but",
    "can", "all", "job", "work", "experience",
    "required", "skills", "a", "an", "in", "is",
    "to", "of", "looking", "on", "at", "as",
    "we", "be", "or", "by", "their", "they",
    "about", "using", "ability", "good"
}


def calculate_keyword_score(resume_text, job_description):

    resume_words = set(
        re.findall(r"\b[a-zA-Z0-9+#.]+\b", resume_text.lower())
    )

    job_words = set(
        re.findall(r"\b[a-zA-Z0-9+#.]+\b", job_description.lower())
    )

    job_keywords = job_words - COMMON_WORDS

    matched = resume_words.intersection(job_keywords)

    missing = job_keywords - resume_words

    if job_keywords:
        score = round(
            len(matched) / len(job_keywords) * 100,
            2
        )
    else:
        score = 0

    return score, sorted(matched), sorted(missing)


# =====================================================
# 8. SKILL GAP ANALYSIS
# =====================================================

SKILLS_LIST = [
    "python",
    "java",
    "javascript",
    "html",
    "css",
    "sql",
    "flask",
    "django",
    "react",
    "node.js",
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "ai",
    "streamlit",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "git",
    "github",
    "api",
    "database management",
    "communication",
    "problem solving",
    "leadership",
    "teamwork",
    "cloud computing",
    "aws",
    "docker",
    "excel"
]


def calculate_skill_gaps(resume_text, job_description):

    resume_lower = resume_text.lower()
    job_lower = job_description.lower()

    required_skills = [
        skill for skill in SKILLS_LIST
        if skill in job_lower
    ]

    matched_skills = [
        skill for skill in required_skills
        if skill in resume_lower
    ]

    missing_skills = [
        skill for skill in required_skills
        if skill not in resume_lower
    ]

    return matched_skills, missing_skills


# =====================================================
# 9. NAVIGATION
# =====================================================

st.sidebar.title("📄 AI Resume Builder")

st.sidebar.caption("Build • Analyze • Improve")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Resume Builder",
        "ATS Score Checker",
        "Analysis History"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "An academic project demonstrating "
    "machine learning inference and resume analysis."
)


# =====================================================
# 10. DASHBOARD
# =====================================================

if menu == "Dashboard":

    st.markdown(
        '<div class="main-title">AI Resume Builder & ATS Checker</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Create resumes, analyze job relevance, '
        'and identify missing skills.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    total_analyses = len(st.session_state.analysis_history)

    if total_analyses > 0:

        average_score = round(
            sum(
                item["final_score"]
                for item in st.session_state.analysis_history
            ) / total_analyses,
            2
        )

        best_score = max(
            item["final_score"]
            for item in st.session_state.analysis_history
        )

    else:

        average_score = 0
        best_score = 0

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Analyses Completed",
        total_analyses
    )

    col2.metric(
        "Average ATS Score",
        f"{average_score}%"
    )

    col3.metric(
        "Best ATS Score",
        f"{best_score}%"
    )

    st.divider()

    st.subheader("Welcome!")

    st.write(
        "This application helps users create a resume and "
        "compare it with a job description."
    )

    st.subheader("Project Features")

    feature1, feature2 = st.columns(2)

    with feature1:

        st.markdown("### 📝 Resume Builder")

        st.write(
            "Enter your personal details, education, skills "
            "and projects to generate a resume."
        )

        st.markdown("### 📂 Resume Upload")

        st.write(
            "Upload PDF, DOCX or TXT resumes for analysis."
        )

    with feature2:

        st.markdown("### 🤖 ML-Based Analysis")

        st.write(
            "Uses a pretrained Sentence Transformer model "
            "to calculate semantic similarity."
        )

        st.markdown("### 📊 Skill Gap Analysis")

        st.write(
            "Find keywords and skills that are present "
            "or missing in your resume."
        )

    st.divider()

    st.subheader("How the application works")

    st.markdown("""
    1. Create a resume or upload an existing resume.
    2. Enter the job description.
    3. Run the resume analysis.
    4. View semantic similarity and keyword scores.
    5. Identify missing skills.
    6. Download the analysis report.
    """)

    st.caption(
        "Note: The combined score is an experimental project metric, "
        "not a certified ATS score or hiring prediction."
    )


# =====================================================
# 11. RESUME BUILDER
# =====================================================

elif menu == "Resume Builder":

    st.header("📄 Professional Resume Builder")

    st.write(
        "Enter your information to create and download your resume."
    )

    with st.form("resume_form"):

        st.subheader("Personal Information")

        name = st.text_input("Full Name")

        email = st.text_input("Email Address")

        phone = st.text_input("Phone Number")

        st.subheader("Education")

        education = st.text_area(
            "Enter your education details",
            height=120
        )

        st.subheader("Professional Skills")

        skills = st.text_area(
            "Enter your technical and soft skills",
            height=120
        )

        st.subheader("Projects")

        projects = st.text_area(
            "Describe your projects",
            height=150
        )

        submitted = st.form_submit_button(
            "Generate My Resume",
            type="primary"
        )

    if submitted:

        if not name.strip():

            st.error("Please enter your full name.")

        elif not email.strip():

            st.error("Please enter your email address.")

        else:

            st.session_state.resume_data = {
                "name": name,
                "email": email,
                "phone": phone,
                "education": education,
                "skills": skills,
                "projects": projects
            }

            st.success("Your resume was generated successfully!")

    if st.session_state.resume_data is not None:

        data = st.session_state.resume_data

        st.divider()

        st.header("Resume Preview")

        st.title(data["name"])

        st.write("📧", data["email"])

        st.write("📞", data["phone"])

        st.subheader("Education")
        st.write(data["education"])

        st.subheader("Skills")
        st.write(data["skills"])

        st.subheader("Projects")
        st.write(data["projects"])

        pdf_file = generate_resume_pdf(
            data["name"],
            data["email"],
            data["phone"],
            data["education"],
            data["skills"],
            data["projects"]
        )

        st.download_button(
            label="📥 Download Resume as PDF",
            data=pdf_file,
            file_name="My_Resume.pdf",
            mime="application/pdf",
            type="primary"
        )


# =====================================================
# 12. ATS SCORE CHECKER
# =====================================================

elif menu == "ATS Score Checker":

    st.header("🤖 AI-Powered ATS Score Checker")

    st.write(
        "Upload your resume or paste its text, then compare it "
        "with the job description."
    )

    uploaded_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx", "txt"]
    )

    manual_resume = st.text_area(
        "Or paste your resume text here",
        height=200
    )

    job_description = st.text_area(
        "Paste the Job Description",
        height=200
    )

    if st.button("Analyze Resume", type="primary"):

        resume_text = manual_resume.strip()

        resume_name = "Pasted resume"

        if uploaded_file is not None:

            extracted_text = extract_resume_text(uploaded_file)

            if extracted_text.strip():

                resume_text = extracted_text.strip()

                resume_name = uploaded_file.name

            else:

                st.error(
                    "No readable text was extracted from the uploaded file. "
                    "Try a text-based PDF, DOCX or TXT file, or paste the text."
                )

                st.stop()

        if not resume_text:

            st.error("Please upload a resume or paste resume text.")

        elif not job_description.strip():

            st.error("Please enter a job description.")

        else:

            try:

                with st.spinner(
                    "Loading the ML model and analyzing your resume..."
                ):

                    ml_result = analyze_similarity(
                        resume_text,
                        job_description
                    )

                    semantic_score = ml_result["similarity_score"]

                    keyword_score, matched_keywords, missing_keywords = (
                        calculate_keyword_score(
                            resume_text,
                            job_description
                        )
                    )

                    final_score = round(
                        semantic_score * 0.60 +
                        keyword_score * 0.40
                    )

                    matched_skills, missing_skills = (
                        calculate_skill_gaps(
                            resume_text,
                            job_description
                        )
                    )

                if final_score >= 80:

                    suggestions = [
                        "Your resume has strong relevance to this job description.",
                        "Keep your resume clear and easy to read.",
                        "Check that your contact information is correct."
                    ]

                elif final_score >= 60:

                    suggestions = [
                        "Improve the missing keywords in your resume.",
                        "Add relevant projects and technical skills.",
                        "Make your experience more specific to the job."
                    ]

                elif final_score >= 40:

                    suggestions = [
                        "Add more skills mentioned in the job description.",
                        "Include relevant projects and practical experience.",
                        "Rewrite some descriptions using relevant job terminology."
                    ]

                else:

                    suggestions = [
                        "Review the job description carefully.",
                        "Add relevant education, skills and projects.",
                        "Highlight experience that matches the job requirements."
                    ]

                from datetime import datetime

                analysis_date = datetime.now().strftime(
                    "%d-%m-%Y %H:%M"
                )

                report_data = {
                    "resume_name": resume_name,
                    "date": analysis_date,
                    "semantic_score": semantic_score,
                    "keyword_score": keyword_score,
                    "final_score": final_score,
                    "matched_keywords": matched_keywords,
                    "missing_keywords": missing_keywords,
                    "matched_skills": matched_skills,
                    "missing_skills": missing_skills,
                    "suggestions": suggestions
                }

                st.session_state.latest_analysis = report_data

                st.session_state.analysis_history.append(
                    report_data.copy()
                )

                st.success("Resume analysis completed!")

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )

    # Display the latest analysis

    if st.session_state.latest_analysis is not None:

        report = st.session_state.latest_analysis

        st.divider()

        st.subheader("📊 ATS Analysis Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Combined ATS Score",
            f"{report['final_score']}%"
        )

        col2.metric(
            "Semantic Similarity",
            f"{report['semantic_score']}%"
        )

        col3.metric(
            "Keyword Matching",
            f"{report['keyword_score']}%"
        )

        st.progress(
            report["final_score"] / 100
        )

        if report["final_score"] >= 80:

            st.success(
                "Excellent! Your resume shows strong relevance "
                "to the job description."
            )

        elif report["final_score"] >= 60:

            st.info(
                "Good match! Consider improving missing skills "
                "and keywords."
            )

        elif report["final_score"] >= 40:

            st.warning(
                "Moderate match. Your resume needs more alignment "
                "with the job requirements."
            )

        else:

            st.error(
                "Low match. Review the job description and improve "
                "your resume accordingly."
            )

        with st.expander("View detailed score breakdown"):

            st.write(
                "Semantic Similarity:",
                report["semantic_score"],
                "%"
            )

            st.write(
                "Keyword Matching:",
                report["keyword_score"],
                "%"
            )

            st.write(
                "Combined ATS Score:",
                report["final_score"],
                "/100"
            )

            st.write(
                "Formula: (Semantic Similarity × 0.60) + "
                "(Keyword Matching × 0.40)"
            )

        st.divider()

        st.subheader("Matched Keywords")

        if report["matched_keywords"]:

            st.write(
                ", ".join(report["matched_keywords"])
            )

        else:

            st.write("No matching keywords found.")

        st.subheader("Missing Keywords")

        if report["missing_keywords"]:

            st.write(
                ", ".join(report["missing_keywords"])
            )

        else:

            st.write("No missing keywords found.")

        st.divider()

        st.subheader("Skill Gap Analysis")

        skill_col1, skill_col2 = st.columns(2)

        with skill_col1:

            st.markdown("**Matched Skills**")

            if report["matched_skills"]:

                for skill in report["matched_skills"]:
                    st.write("✅", skill)

            else:

                st.write("No matched skills found.")

        with skill_col2:

            st.markdown("**Skills to Improve**")

            if report["missing_skills"]:

                for skill in report["missing_skills"]:
                    st.write("❌", skill)

            else:

                st.write("No missing skills detected from the skill list.")

        st.divider()

        st.subheader("Suggestions")

        for suggestion in report["suggestions"]:

            st.write("💡", suggestion)

        st.caption(
            "ML Model: sentence-transformers/all-MiniLM-L6-v2"
        )

        st.caption(
            "The semantic similarity is generated using a pretrained "
            "ML model. Keyword matching and skill-gap detection use "
            "rule-based logic. The combined score is an experimental "
            "project metric, not an official ATS score."
        )

        st.divider()

        st.subheader("Download Your Analysis Report")

        pdf_report = generate_ats_pdf(report)

        st.download_button(
            "📥 Download ATS Report as PDF",
            data=pdf_report,
            file_name="ATS_Analysis_Report.pdf",
            mime="application/pdf"
        )

        text_report = f"""
AI RESUME BUILDER - ATS ANALYSIS REPORT

Resume: {report['resume_name']}
Date: {report['date']}

COMBINED ATS SCORE: {report['final_score']}%

Semantic Similarity: {report['semantic_score']}%
Keyword Matching: {report['keyword_score']}%

MATCHED KEYWORDS:
{', '.join(report['matched_keywords'])}

MISSING KEYWORDS:
{', '.join(report['missing_keywords'])}

MATCHED SKILLS:
{', '.join(report['matched_skills'])}

MISSING SKILLS:
{', '.join(report['missing_skills'])}

SUGGESTIONS:
{chr(10).join(report['suggestions'])}

ML MODEL:
sentence-transformers/all-MiniLM-L6-v2

Note:
This is an experimental project score, not an official ATS result.
"""

        st.download_button(
            "📄 Download ATS Report as TXT",
            data=text_report,
            file_name="ATS_Analysis_Report.txt",
            mime="text/plain"
        )


# =====================================================
# 13. ANALYSIS HISTORY
# =====================================================

elif menu == "Analysis History":

    st.header("📚 Resume Analysis History")

    history = st.session_state.analysis_history

    if not history:

        st.info(
            "No analysis history yet. Complete an ATS analysis "
            "to see your results here."
        )

    else:

        st.write(
            f"You have completed {len(history)} resume analysis "
            "session(s) during this Streamlit session."
        )

        for index, item in enumerate(reversed(history), start=1):

            with st.expander(
                f"Analysis {len(history) - index + 1} — "
                f"{item['resume_name']} — {item['final_score']}%"
            ):

                st.write("Date:", item["date"])

                st.write(
                    "Combined ATS Score:",
                    f"{item['final_score']}%"
                )

                st.write(
                    "Semantic Similarity:",
                    f"{item['semantic_score']}%"
                )

                st.write(
                    "Keyword Matching:",
                    f"{item['keyword_score']}%"
                )

                st.write(
                    "Matched Skills:",
                    ", ".join(item["matched_skills"]) or "None"
                )

                st.write(
                    "Missing Skills:",
                    ", ".join(item["missing_skills"]) or "None"
                )

        st.divider()

        st.subheader("Export Analysis History")

        csv_buffer = StringIO()

        writer = csv.writer(csv_buffer)

        writer.writerow([
            "Resume",
            "Date",
            "Combined ATS Score",
            "Semantic Similarity",
            "Keyword Matching",
            "Matched Skills",
            "Missing Skills"
        ])

        for item in history:

            writer.writerow([
                item["resume_name"],
                item["date"],
                item["final_score"],
                item["semantic_score"],
                item["keyword_score"],
                ", ".join(item["matched_skills"]),
                ", ".join(item["missing_skills"])
            ])

        st.download_button(
            "📊 Download History as CSV",
            data=csv_buffer.getvalue(),
            file_name="Resume_Analysis_History.csv",
            mime="text/csv"
        )

        if st.button("Clear Analysis History"):

            st.session_state.analysis_history = []

            st.session_state.latest_analysis = None

            st.success("Analysis history cleared.")

            st.rerun()


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center>AI Resume Builder & ATS Score Checker | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
