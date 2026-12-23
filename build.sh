#!/usr/bin/env bash
set -o errexit

pip install -r requirements.txt

python -m nltk.downloader stopwords

python manage.py collectstatic --noinput
