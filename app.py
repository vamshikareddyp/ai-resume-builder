from flask import Flask, render_template, request, send_file
import re
from reportlab.pdfgen import canvas
from io import BytesIO

app = Flask(__name__)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Resume Builder
@app.route("/generate", methods=["POST"])
def generate():

    name = request.form.get("name")
    email = request.form.get("email")
    phone = request.form.get("phone")
    education = request.form.get("education")
    skills = request.form.get("skills")
    projects = request.form.get("projects")

    return render_template(
        "index.html",
        resume=True,
        name=name,
        email=email,
        phone=phone,
        education=education,
        skills=skills,
        projects=projects
    )


# ATS Score Checker
@app.route("/ats", methods=["POST"])
def ats():

    resume_text = request.form.get("resume_text", "").lower()
    job_description = request.form.get("job_description", "").lower()

    resume_words = set(re.findall(r'\b[a-zA-Z0-9+#.]+\b', resume_text))
    job_words = set(re.findall(r'\b[a-zA-Z0-9+#.]+\b', job_description))

    common_words = {
    "the", "and", "for", "with", "you", "are",
    "this", "that", "from", "your", "have", "will",
    "our", "who", "has", "was", "were", "but",
    "can", "all", "job", "work", "experience",
    "required", "skills", "a", "an", "in",
    "is", "to", "of", "looking", "on", "at",
    "as", "we", "be", "or", "by"
}

    job_keywords = job_words - common_words

    matched = resume_words.intersection(job_keywords)
    missing = job_keywords - resume_words

    if job_keywords:
        score = round((len(matched) / len(job_keywords)) * 100)
    else:
        score = 0

    return render_template(
        "index.html",
        ats_result=True,
        score=score,
        matched=sorted(matched),
        missing=sorted(missing)
    )


@app.route("/download", methods=["POST"])
def download():

    name = request.form.get("name", "")
    email = request.form.get("email", "")
    phone = request.form.get("phone", "")
    education = request.form.get("education", "")
    skills = request.form.get("skills", "")
    projects = request.form.get("projects", "")

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer)

    y = 800

    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(50, y, name[:50])
    y -= 40

    pdf.setFont("Helvetica", 11)

    details = [
        "Email: " + email,
        "Phone: " + phone,
        "",
        "EDUCATION",
        education,
        "",
        "SKILLS",
        skills,
        "",
        "PROJECTS",
        projects
    ]

    for line in details:
        if y < 60:
            pdf.showPage()
            y = 800
            pdf.setFont("Helvetica", 11)

        pdf.drawString(50, y, line[:95])
        y -= 22

    pdf.save()
    buffer.seek(0)

    return send_file(
        buffer,
        as_attachment=True,
        download_name="My_Resume.pdf",
        mimetype="application/pdf"
    )
if __name__ == "__main__":
    app.run(debug=False)