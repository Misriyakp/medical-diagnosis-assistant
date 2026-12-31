from pathlib import Path
import streamlit as st
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODELS = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite",
          "gemini-2.5-flash"]

RULES = (
    "You are a health information assistant inside a student project. "
    "Answer ONLY using the notes provided. If the notes do not cover the "
    "question, say you do not have that information and suggest seeing a "
    "doctor. Never diagnose, and never give medicine doses. Use simple "
    "language, at most 120 words. If the question suggests an emergency, "
    "tell the person to call emergency services immediately."
)

CHUNKS = []
for f in sorted(Path("knowledge").glob("*.txt")):
    for part in f.read_text(encoding="utf-8").split("## "):
        if part.strip():
            CHUNKS.append(part.strip())

VEC = TfidfVectorizer(stop_words="english")
MATRIX = VEC.fit_transform(CHUNKS)

def retrieve(question, k=3):
    sims = cosine_similarity(VEC.transform([question]), MATRIX)[0]
    best = sims.argsort()[::-1][:k]
    return [CHUNKS[i] for i in best if sims[i] > 0.05]

@st.cache_data(show_spinner=False, ttl=3600)
def answer(question):
    found = retrieve(question)
    if not found:
        return ("I don't have information on that. Please ask a doctor "
                "or pharmacist.", [])
    titles = [c.split("\n")[0] for c in found]
    prompt = "NOTES:\n" + "\n\n".join(found) + f"\n\nQUESTION: {question}"

    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=15000))  # 15 seconds
    for model in MODELS:
        try:
            r = client.models.generate_content(
                model=model, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=RULES))
            return r.text, titles
        except Exception as e:
            print("Model failed:", model, e)  # shows in the Terminal
    # Backup if the AI service fails: show the best matching note
    return found[0], titles[:1]