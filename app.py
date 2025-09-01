import os
import json
import time
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from rapidfuzz import process, fuzz
import openai
from dotenv import load_dotenv
from typing import Dict, List

load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_KEY

if not OPENAI_KEY:
    print("⚠️ Warning: OPENAI_API_KEY not set. AI fallback will not work.")

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

FAQ_FILE = "faqs.json"
LOG_FILE = "interactions.log"
FUZZY_THRESHOLD = 72
MAX_HISTORY = 12

session_histories: Dict[str, List[Dict]] = {}

if os.path.exists(FAQ_FILE):
    with open(FAQ_FILE, "r", encoding="utf-8") as f:
        FAQ_DB = json.load(f)
else:
    FAQ_DB = {}

FAQ_KEYS = list(FAQ_DB.keys())

def log_interaction(entry: dict):
    entry["ts"] = time.time()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def add_history(session_id: str, role: str, content: str):
    h = session_histories.setdefault(session_id, [])
    h.append({"role": role, "content": content, "ts": time.time()})
    if len(h) > MAX_HISTORY:
        session_histories[session_id] = h[-MAX_HISTORY:]

def detect_language(text: str) -> str:
    if not OPENAI_KEY:
        return "en"
    try:
        prompt = f"Detect the ISO 639-1 language code of this text:\n\"{text}\""
        resp = openai.Completion.create(model="text-davinci-003", prompt=prompt, max_tokens=3)
        code = resp.choices[0].text.strip().lower()
        return code if len(code) == 2 else "en"
    except Exception:
        return "en"

def translate(text: str, target_lang: str) -> str:
    if not OPENAI_KEY:
        return text
    try:
        system = f"Translate to {target_lang}. Reply only with the translation."
        resp = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
            temperature=0.2
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return text

def ask_openai(system_prompt: str, user_message: str, history: List[Dict]) -> str:
    if not OPENAI_KEY:
        return "Sorry — AI fallback is unavailable."
    messages = [{"role": "system", "content": system_prompt}]
    messages += history[-MAX_HISTORY:]
    messages.append({"role": "user", "content": user_message})
    resp = openai.ChatCompletion.create(model="gpt-3.5-turbo", messages=messages, temperature=0.3)
    return resp.choices[0].message.content.strip()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    user_text = data.get("message", "").strip()
    session_id = data.get("session_id", "anon")

    if not user_text:
        return jsonify({"error": "No message provided"}), 400

    add_history(session_id, "user", user_text)
    detected_lang = detect_language(user_text)

    english_text = user_text if detected_lang == "en" else translate(user_text, "English")
    best = process.extractOne(english_text, FAQ_KEYS, scorer=fuzz.token_set_ratio)
    matched_question, score = (best[0], int(best[1])) if best else (None, 0)

    if score >= FUZZY_THRESHOLD and matched_question:
        answer = FAQ_DB.get(matched_question, "")
        reply = answer if detected_lang == "en" else translate(answer, detected_lang)
        log_interaction({
            "type": "faq",
            "session": session_id,
            "user": user_text,
            "matched_question": matched_question,
            "score": score,
            "reply": reply,
            "language": detected_lang
        })
        add_history(session_id, "assistant", reply)
        return jsonify({
            "reply": reply,
            "matched_faq": matched_question,
            "score": score,
            "detected_language": detected_lang
        })

    top_matches = process.extract(english_text, FAQ_KEYS, scorer=fuzz.token_set_ratio, limit=3)
    context = "\n".join([f"Q: {q}\nA: {FAQ_DB[q]}" for q, _, _ in top_matches])
    system_prompt = (
        "You are a helpful campus assistant. Use the FAQ context below if relevant. "
        "If not, answer concisely and politely.\n\nFAQ context:\n" + context
    )
    reply = ask_openai(system_prompt, user_text, session_histories.get(session_id, []))
    reply = translate(reply, detected_lang) if detected_lang != "en" else reply

    log_interaction({
        "type": "ai",
        "session": session_id,
        "user": user_text,
        "reply": reply,
        "language": detected_lang
    })
    add_history(session_id, "assistant", reply)

    return jsonify({
        "reply": reply,
        "matched_faq": None,
        "score": score,
        "detected_language": detected_lang
    })

if __name__ == "__main__":
    print("🚀 Starting server at http://127.0.0.1:5000")
    app.run(debug=True, port=5000)