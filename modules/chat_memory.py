
MAX_HISTORY_MESSAGES = 6
MAX_MESSAGE_LENGTH = 1000


def get_recent_history(history: list) -> list:

    recent_history = []

    for message in history[-MAX_HISTORY_MESSAGES:]:

        role = message.get("role")
        content = message.get("content", "")

        if role in ("user", "assistant") and content.strip():

            recent_history.append({
                "role": role,
                "content": content[:MAX_MESSAGE_LENGTH],
            })

    return recent_history


def build_retrieval_query(
    question: str,
    history: list
) -> str:

    question = question.strip()

    follow_up_prefixes = (
        "peki ",
        "o zaman ",
        "ama ",
        "ya ",
        "bunu ",
        "buna ",
        "bundan ",
        "bu durumda ",
        "sonra ",
        "maalesef",
        "henüz",
        "ne yazık ki",
        "az önce",
        "çok geç",
        "şimdi ne",
        "zaten yaptım",
        "yapmıştım",
    )

    is_follow_up = (
        question.lower().startswith(follow_up_prefixes)
        or len(question.split()) <= 3
    )

    if not history or not is_follow_up:
        return question

    previous_questions = [
        message["content"]
        for message in get_recent_history(history)
        if message["role"] == "user"
    ]

    if not previous_questions:
        return question

    context = " ".join(previous_questions[-2:])

    return f"{context} {question}"


def build_history_context(history: list) -> str:

    lines = []

    for message in get_recent_history(history):

        role = (
            "Kullanıcı"
            if message["role"] == "user"
            else "Asistan"
        )

        lines.append(
            f"{role}: {message['content']}"
        )

    return "\n".join(lines)
