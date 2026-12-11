
import json
import re
import numpy as np

from pathlib import Path
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = Path(__file__).resolve().parents[1]
INDEX_DIR = BASE_DIR / "knowledge" / "index_v2"

MODEL_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

SEMANTIC_WEIGHT = 0.65
LEXICAL_WEIGHT = 0.35
CATEGORY_BOOST = 0.20


CATEGORY_KEYWORDS = {
    "cargo_fraud": ["kargo", "ptt", "gönderi"],
    "phishing": ["oltalama", "phishing", "smishing", "vishing"],
    "social_media_fraud": ["instagram", "facebook", "sosyal medya"],
    "shopping_fraud": ["alışveriş", "satıcı"],
    "phone_fraud": ["polis", "savcı", "telefon"],
    "investment_fraud": ["yatırım", "kripto"],
    "job_fraud": ["iş başvuru", "iş ilan", "staj"],
    "ai_deepfake_fraud": ["deepfake", "ses taklidi"],
    "malware_qr": ["qr kod", "zararlı yazılım"],
}


# 1. Turkce metin normalizasyonu

def normalize(text):

    return (
        text.casefold()
        .replace("\u0307", "")
        .replace("ı", "i")
    )


# 2. Embedding modeli ve vektor indeksini yukle

@lru_cache(maxsize=1)
def load_retriever():

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True
    )

    embeddings = np.load(
        INDEX_DIR / "embeddings.npy",
        allow_pickle=False
    )

    with open(
        INDEX_DIR / "metadata.json",
        encoding="utf-8"
    ) as f:
        metadata = json.load(f)

    if embeddings.ndim != 2:
        raise ValueError("Gecersiz embedding matrisi.")

    if len(embeddings) != len(metadata):
        raise ValueError("Metadata sayisi uyusmuyor.")

    if embeddings.shape[1] != model.get_embedding_dimension():
        raise ValueError("Embedding boyutlari uyusmuyor.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Gecersiz embedding degerleri.")

    return model, embeddings, metadata


# 3. TF-IDF indeksini hazirla

@lru_cache(maxsize=1)
def load_lexical_index():

    _, _, metadata = load_retriever()

    titles = [
        normalize(doc["title"])
        for doc in metadata
    ]

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=False,
        sublinear_tf=True
    )

    tfidf_matrix = vectorizer.fit_transform(titles)

    return vectorizer, tfidf_matrix


# 4. Ana Hybrid Retriever fonksiyonu

def retrieve_documents(
    question: str,
    top_k: int = 3,
    min_score: float = 0.30
) -> list:

    if not isinstance(question, str) or not question.strip():
        return []

    if top_k < 1:
        return []

    model, embeddings, metadata = load_retriever()

    vectorizer, tfidf_matrix = load_lexical_index()

    question = question.strip()

    # Semantic Search

    query_vector = model.encode(
        question,
        normalize_embeddings=True
    )

    semantic_scores = embeddings @ query_vector

    # Lexical Search

    normalized_question = normalize(question)

    lexical_query = vectorizer.transform(
        [normalized_question]
    )

    lexical_scores = (
        tfidf_matrix @ lexical_query.T
    ).toarray().ravel()

    # Category Matching

    matched_categories = {
        category
        for category, keywords in CATEGORY_KEYWORDS.items()
        if any(
            re.search(
                r"\b" + re.escape(normalize(word)),
                normalized_question
            )
            for word in keywords
        )
    }

    category_scores = np.array([
        CATEGORY_BOOST
        if doc["category"] in matched_categories
        else 0.0
        for doc in metadata
    ])

    # Hybrid Ranking

    hybrid_scores = (
        SEMANTIC_WEIGHT * semantic_scores
        + LEXICAL_WEIGHT * lexical_scores
        + category_scores
    )

    # Aday filtreleme

    category_mask = category_scores > 0

    valid_indices = np.flatnonzero(
        (semantic_scores >= min_score)
        |
        (
            category_mask
            & (semantic_scores >= 0.15)
            & (lexical_scores >= 0.10)
        )
    )

    if len(valid_indices) == 0:
        return []

    # En alakali dokumanlari sirala

    ranked_indices = valid_indices[
        np.argsort(
            hybrid_scores[valid_indices]
        )[::-1][:top_k]
    ]

    results = []

    for idx in ranked_indices:

        document = metadata[idx].copy()

        document["similarity_score"] = round(
            float(semantic_scores[idx]), 4
        )

        document["lexical_score"] = round(
            float(lexical_scores[idx]), 4
        )

        document["category_score"] = round(
            float(category_scores[idx]), 4
        )

        document["hybrid_score"] = round(
            float(hybrid_scores[idx]), 4
        )

        results.append(document)

    return results
