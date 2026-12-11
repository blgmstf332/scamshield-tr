
import numpy as np

from functools import lru_cache
from sklearn.feature_extraction.text import TfidfVectorizer

from modules.retriever import (
    load_retriever,
    normalize,
)


@lru_cache(maxsize=1)
def load_lexical_index():

    _, _, metadata = load_retriever()

    texts = [
        normalize(
            doc["title"] + " " +
            doc["title"] + " " +
            doc["content"]
        )
        for doc in metadata
    ]

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        lowercase=False,
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix


def retrieve_documents(
    question: str,
    top_k: int = 3,
    min_score: float = 0.30
) -> list:

    if not isinstance(question, str):
        return []

    if not question.strip() or top_k < 1:
        return []

    model, embeddings, metadata = load_retriever()
    vectorizer, matrix = load_lexical_index()

    # Semantic Search
    query_vector = model.encode(
        question.strip(),
        normalize_embeddings=True
    )

    semantic_scores = embeddings @ query_vector

    # Lexical Search
    lexical_query = vectorizer.transform(
        [normalize(question)]
    )

    lexical_scores = (
        matrix @ lexical_query.T
    ).toarray().ravel()

    # Hybrid Ranking
    hybrid_scores = (
        0.65 * semantic_scores
        + 0.35 * lexical_scores
    )

    # Aday secimi
    valid_indices = np.flatnonzero(
        (semantic_scores >= min_score)
        |
        (
            (semantic_scores >= 0.15)
            & (lexical_scores >= 0.22)
        )
    )

    if len(valid_indices) == 0:
        return []

    ranked_indices = valid_indices[
        np.argsort(
            hybrid_scores[valid_indices]
        )[::-1][:top_k]
    ]

    results = []

    for idx in ranked_indices:

        doc = metadata[idx].copy()

        doc["similarity_score"] = round(
            float(semantic_scores[idx]), 4
        )

        doc["lexical_score"] = round(
            float(lexical_scores[idx]), 4
        )

        doc["hybrid_score"] = round(
            float(hybrid_scores[idx]), 4
        )

        results.append(doc)

    return results
