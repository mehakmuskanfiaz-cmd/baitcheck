import re

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"(https?://|www\.)\S+|\b[\w-]+\.(com|net|org|info|xyz|top|ly|co|pk|in|uk)\b(/\S*)?", " urltoken ", t)
    t = re.sub(r"(rs\.?|pkr|usd|\$|£|€)\s?\d[\d,.]*", " moneytoken ", t)
    t = re.sub(r"\+?\d[\d\s-]{8,}\d", " phonetoken ", t)
    t = re.sub(r"\d+", " numtoken ", t)
    return " ".join(re.findall(r"[a-z']+", t))
