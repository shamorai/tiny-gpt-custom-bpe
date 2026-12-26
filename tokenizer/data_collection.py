import requests
from bs4 import BeautifulSoup

headers = {
    "User-Agent": "Mozilla/5.0"
}

urls =[
    "https://en.wikipedia.org/wiki/Artificial_intelligence",
    "https://en.wikipedia.org/wiki/Machine_learning",
    "https://en.wikipedia.org/wiki/Deep_learning",
    "https://en.wikipedia.org/wiki/Generative_artificial_intelligence"
]

corpus = []

for url in urls:
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.text, "html.parser")

    for p in soup.find_all("p"):
        text = p.get_text(separator=" ", strip=True)
        if len(text) > 20:  # Filter out very short paragraphs
          corpus.append(text)

print(f"Collected {len(corpus)} paragraphs from Wikipedia.")   

with open("corpus.txt", "w", encoding="utf-8") as f:
    for line in corpus:
        f.write(line + "\n")


import re

def clean_Text(text):
    # Remove citation referneces like [1], [2], etc.
    text = re.sub(r'\[[^\]]+\]', '', text)

    text = re.sub(r'\s+', ' ', text)# Replace multiple whitespace with single space

    return text.strip()

cleaned_corpus = []

for line in corpus:
    cleaned = clean_Text(line)
    if len(cleaned.split()) > 8:  # Filter out very short paragraphs
        cleaned_corpus.append(cleaned)

print(f"Cleaned corpus contains {len(cleaned_corpus)} paragraphs after filtering.")

with open("cleaned_corpus.txt", "w", encoding="utf-8") as f:
    for line in cleaned_corpus:
        f.write(line + "\n")