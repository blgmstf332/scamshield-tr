from modules.privacy import mask_sensitive_text, mask_history
import os
from functools import lru_cache
from modules.query_expansion import expand_query
from google import genai
from google.genai import types
from google.genai.errors import APIError
import httpx2
import re
from modules.retriever_v3 import retrieve_documents
from modules.prompts import SYSTEM_PROMPT, build_prompt
from modules.small_talk import small_talk_answer
from modules.chat_memory import (
    build_retrieval_query,
    build_history_context,
)

MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.1-flash-lite"


@lru_cache(maxsize=1)
def get_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY bulunamadi.")

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=15000,
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )
    )


def ask_chatbot(question: str, history: list | None = None) -> dict:

    if not isinstance(question, str) or not question.strip():
        return {
            "status": "error",
            "answer": "Lütfen bir soru yazın.",
            "sources": [],
        }

    question = question.strip()
    history = history or []

    # Selam, nasılsın, teşekkürler gibi mesajlar bilgi tabanında karşılık
    # bulamaz. Bunlara yerel, sabit bir cevap ver; RAG ve Gemini çağrılmaz.
    small_talk = small_talk_answer(question)
    if small_talk:
        return {
            "status": "small_talk",
            "answer": small_talk,
            "sources": [],
        }

       # Hassas verileri yerel ortamda maskele
    question = mask_sensitive_text(question)
    history = mask_history(history or [])

    # Arama sorgusunu hazirla
    retrieval_query = build_retrieval_query(question, history)
    retrieval_query = expand_query(retrieval_query)
    try:

        documents = retrieve_documents(
    retrieval_query,
    top_k=3,
    min_score=0.30,
)
        if not documents:
            return {
                "status": "no_context",
                "answer": (
                    "Bu soruyla ilgili bilgi tabanımda "
                    "yeterli kaynak bulamadım. "
                    "Dolandırıcılık ve dijital güvenlik "
                    "konularında yardımcı olabilirim."
                ),
                "sources": [],
            }

        # 2. Prompt
        prompt = build_prompt(question, documents)

        history_context = build_history_context(history)

        if history_context:
            prompt = (
                "ONCEKI KONUSMA GECMISI:\n"
                + history_context
                + "\n\n"
                + prompt
            )

                # 3. Gemini istemcisi
        client = get_client()

        generation_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=1024
        )

        selected_model = MODEL_NAME

        try:

            response = client.models.generate_content(
                model=selected_model,
                contents=prompt,
                config=generation_config
            )

        except (
            APIError,
            httpx2.TimeoutException,
            httpx2.NetworkError
        ) as exc:

            if isinstance(exc, APIError):
                if exc.code not in (408, 500, 502, 503, 504):
                    raise

            print(
                "Ana model erisilemiyor. "
                "Yedek modele geciliyor."
            )

            selected_model = FALLBACK_MODEL

            response = client.models.generate_content(
                model=selected_model,
                contents=prompt,
                config=generation_config
            )

        print("Kullanilan model:", selected_model)


        answer = response.text

        if not answer or not answer.strip():
            raise ValueError("Bos model yaniti.")

        # Metin icindeki [1], [2], [3] gibi kaynak numaralarini temizle
        answer = re.sub(r"[ \t]*\[\d+\]", "", answer)
        answer = answer.strip()

        if not answer or not answer.strip():
            raise ValueError("Bos model yaniti.")

        # 5. Kaynak bilgileri

        sources = []

        for i, doc in enumerate(documents, start=1):

            sources.append({
                "number": i,
                "title": doc["title"],
                "source": doc["source"],
                "source_url": doc["source_url"],
                "similarity_score": doc["similarity_score"],
            })

        return {
            "status": "success",
            "answer": answer,
            "model": selected_model,
            "sources": sources,
            "retrieved_count": len(documents),
        }

    except Exception as error:

        print("RAG HATA TURU:", type(error).__name__)

        detail = str(error)
        key = os.getenv("GEMINI_API_KEY")

        if key:
            detail = detail.replace(key, "[GIZLENDI]")

        print("HATA DETAYI:", detail)

        return {
            "status": "error",
            "answer": "Cevap oluşturulurken bir hata oluştu.",
            "sources": [],
        }
