
import os
import re
import pickle
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from django.conf import settings
from django.shortcuts import render

# Load NLTK stopwords
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP_WORDS = set(stopwords.words("english"))

ps = PorterStemmer()

# Load URL model
BASE_DIR = settings.BASE_DIR

with open(os.path.join(BASE_DIR, "ml_models", "phishing_urls_check.pkl"), "rb") as f:
    url_bundle = pickle.load(f)

url_vectorizer = url_bundle["vectorizer"]
url_model = url_bundle["model"]

# Load Email model
with open(os.path.join(BASE_DIR, "ml_models", "phishing_mail_check.pkl"), "rb") as f:
    mail_bundle = pickle.load(f)

mail_vectorizer = mail_bundle["vectorizer"]
mail_model = mail_bundle["model"]


# URL preprocessing
def clean_url(url):
    cleaned = re.sub(r"\s+", "", url.strip().lower())
    text_repr = re.sub(r"^(https?://)?(www\.)?", "", cleaned)
    return text_repr


# Email preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS]
    words = [ps.stem(word) for word in words]
    return " ".join(words)


# Main page
def home(request):
    result = None
    input_text = ""
    prediction_type = ""

    if request.method == "POST":
        input_text = request.POST.get("input_text", "")
        prediction_type = request.POST.get("prediction_type", "")

        if input_text.strip():

            if prediction_type == "url":
                cleaned = clean_url(input_text)
                features = url_vectorizer.transform([cleaned])
                prediction = int(url_model.predict(features)[0])

                result = (
                    "Phishing URL"
                    if prediction == 1
                    else "Legitimate URL"
                )

            elif prediction_type == "mail":
                cleaned = clean_text(input_text)
                features = mail_vectorizer.transform([cleaned])
                prediction = int(mail_model.predict(features)[0])

                result = (
                    "Spam / Phishing Mail"
                    if prediction == 1
                    else "Legitimate Mail"
                )

    return render(request, "detector/home.html", {
        "result": result,
        "input_text": input_text,
        "prediction_type": prediction_type,
    })
