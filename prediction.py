import re, joblib
from functools import lru_cache
from pathlib import Path

CUES = r"\b(otp|pin|password|code|verify|confirm|urgent\w*|immediately|blocked|locked|suspend\w*|won|winner|prize|claim|fee|send|share|click|pay|refund)\b|(?:https?://|www\.)\S+|\b\S+\.(?:xyz|top|ly)\S*"

@lru_cache
def model():
    return joblib.load(Path(__file__).parent / "models/pipeline.joblib")

def predict(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Paste a message to analyze.")
    if len(text) > 2000:
        raise ValueError("Keep the message under 2,000 characters.")
    if len(re.findall(r"[A-Za-z]", text)) < 3:
        raise ValueError("Enter a message with English words.")
    tfidf = model().named_steps["tfidf"]
    if tfidf.transform([text]).nnz == 0:
        raise ValueError("The model doesn't recognise any of these words, so it can't judge this message.")
    words = text.split()
    variants = [text] + [" ".join(words[:i] + words[i+1:]) for i in range(len(words))]
    probs = model().predict_proba(variants)[:, 1]
    p = float(probs[0])
    drivers = sorted(((w, p - float(q)) for w, q in zip(words, probs[1:])), key=lambda x: -x[1])
    return {"probability": p, "label": "Fraudulent" if p >= 0.5 else "Legitimate",
            "risk": "High" if p >= 0.7 else "Medium" if p >= 0.4 else "Low",
            "keywords": sorted({m.group(0) for m in re.finditer(CUES, text, re.I)}),
            "drivers": [(w, d) for w, d in drivers[:5] if d > 0.005]}
