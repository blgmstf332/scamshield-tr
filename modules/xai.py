
import math
import re
import torch

from modules.berturk_v3 import (
    preprocess_text,
    load_model,
    LABELS,
    DEVICE,
)


def explain_prediction(text: str, top_k: int = 5) -> dict:

    processed = preprocess_text(text)

    if not processed:
        raise ValueError("Metin bos olamaz.")

    tokenizer, model, multiplier, max_length = load_model()

    inputs = tokenizer(
        processed,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )

    offsets = inputs.pop("offset_mapping")[0].tolist()

    inputs = inputs.to(DEVICE)

    mask_id = tokenizer.mask_token_id

    if mask_id is None:
        raise ValueError("Mask token bulunamadi.")

    # Orijinal model tahmini
    with torch.inference_mode():

        logits = model(**inputs).logits.float()
        logits[:, 2] += math.log(multiplier)

        scores = torch.softmax(logits, dim=-1)[0]

    label_id = int(scores.argmax().item())
    original_score = float(scores[label_id].item())

    # Kelimeleri token konumlariyla eslestir
    groups = []

    for match in re.finditer(r"\S+", processed):

        positions = [
            i for i, (start, end) in enumerate(offsets)
            if end > start
            and start < match.end()
            and end > match.start()
        ]

        if positions:

            groups.append({
                "word": match.group(),
                "positions": positions,
            })

    total_groups = len(groups)

    # CPU performansi icin sinir
    groups = groups[:24]

    explanations = []

    # Maskelenmis girdileri gruplar halinde analiz et
    for start in range(0, len(groups), 8):

        batch = groups[start:start + 8]

        batch_inputs = {
            key: value.repeat(len(batch), 1)
            for key, value in inputs.items()
        }

        for i, group in enumerate(batch):

            batch_inputs["input_ids"][
                i, group["positions"]
            ] = mask_id

        with torch.inference_mode():

            logits = model(**batch_inputs).logits.float()
            logits[:, 2] += math.log(multiplier)

            masked_scores = torch.softmax(
                logits, dim=-1
            )[:, label_id]

        for group, score in zip(batch, masked_scores.tolist()):

            impact = (original_score - score) * 100

            explanations.append({
                "word": group["word"],
                "impact": round(impact, 4),
            })

    explanations.sort(
        key=lambda item: item["impact"],
        reverse=True,
    )

    return {
        "label": LABELS[label_id],
        "model_score": round(original_score, 6),
        "method": "TOKEN_OCCLUSION",
        "analyzed_words": len(groups),
        "total_words": total_groups,
        "important_words": [
            item for item in explanations
            if item["impact"] > 0
        ][:top_k],
    }
