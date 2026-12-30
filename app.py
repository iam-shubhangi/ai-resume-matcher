import streamlit as st
from pypdf import PdfReader
from google import genai
from collections import Counter
import math
import re

st.set_page_config(page_title="AI Resume Matcher", page_icon="📄")
st.title("AI Resume-to-Job Matcher")
st.write("Upload your resume PDF and paste a job description to get your match score and AI feedback.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Gemini API Key", type="password", help="Get a free key from Google AI Studio.")
    st.caption("Your key is only used for this session and is never saved.")

resume_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
job_desc = st.text_area("Paste the Job / Internship Description here", height=200)

STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "you",
    "your", "will", "have", "has", "not", "but", "our", "all", "can",
    "who", "what", "when", "where", "how", "about", "into", "more", "than",
    "also", "they", "their", "been", "being", "which", "would", "could"
}

def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + " "
    return text

def tokenize(text):
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    return [w for w in words if w not in STOP_WORDS]

def compute_cosine_similarity(text1, text2):
    tokens1 = tokenize(text1)
    tokens2 = tokenize(text2)
    if not tokens1 or not tokens2:
        return 0.0

    counts1 = Counter(tokens1)
    counts2 = Counter(tokens2)
    all_words = set(counts1) | set(counts2)

    dot_product = sum(counts1[w] * counts2[w] for w in all_words)
    mag1 = math.sqrt(sum(v * v for v in counts1.values()))
    mag2 = math.sqrt(sum(v * v for v in counts2.values()))
    if mag1 == 0 or mag2 == 0:
        return 0.0
    return (dot_product / (mag1 * mag2)) * 100

def get_ai_feedback(api_key, resume_text, job_desc):
    client = genai.Client(api_key=api_key)
    prompt = f"""
You are a concise technical recruiter reviewing a student's resume for an internship.

Compare the resume and job description below, and respond in clean Markdown with these exact 3 sections:
1. **Missing Technical Skills & Tools** (list ONLY real skills, languages, frameworks, or tools — ignore generic filler words like "candidate", "ideal", or "team").
2. **3 Actionable Improvement Tips** (short, specific tips tailored to this role).
3. **2 Rewritten Resume Bullet Points** (take 2 existing points from the resume and rewrite them so they are sharper and better aligned with the job description — do not invent fake experience).

--- RESUME ---
{resume_text}

--- JOB DESCRIPTION ---
{job_desc}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return response.text

if st.button("Analyze Match"):
    if resume_file is None or not job_desc.strip():
        st.warning("Please upload a PDF resume and paste a job description.")
    else:
        resume_text = extract_text_from_pdf(resume_file)
        score = compute_cosine_similarity(resume_text, job_desc)

        st.subheader(f"Match Score: {score:.1f}%")
        st.progress(min(int(score), 100))

        if not api_key.strip():
            resume_words = set(tokenize(resume_text))
            jd_words = set(tokenize(job_desc))
            missing = sorted(jd_words - resume_words)[:15]
            st.info("Add your Gemini API key in the left sidebar to unlock smart skill filtering, tips, and bullet rewrites.")
            st.subheader("Basic Missing Keywords")
            st.write(", ".join(missing) if missing else "No major keywords missing!")
        else:
            with st.spinner("Generating AI feedback..."):
                try:
                    feedback = get_ai_feedback(api_key.strip(), resume_text, job_desc)
                    st.markdown(feedback)
                except Exception as e:
                    st.error(f"API error: {e}")