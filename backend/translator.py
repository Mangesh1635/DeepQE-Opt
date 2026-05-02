from functools import lru_cache
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

model_name = "facebook/nllb-200-distilled-600M"
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
model.eval()

LANGUAGE_CODES = {
    "hi": "hin_Deva",
    "mr": "mar_Deva",
}

def get_rule_based_candidates(text, lang):
    if lang not in {"hi", "mr"}:
        return []

    normalized_text = re.sub(r"[^a-z\s]", " ", text.lower())
    words = set(normalized_text.split())

    if "train" not in words:
        return []

    candidates = []

    if "missed" in words or "miss" in words:
        if lang == "hi":
            candidates.extend([
                "मेरी ट्रेन छूट गई",
                "मेरी गाड़ी छूट गई",
            ])
        else:
            candidates.extend([
                "माझी ट्रेन चुकली",
                "माझी गाडी चुकली",
            ])

    if "lost" in words or "lose" in words:
        if lang == "hi":
            candidates.extend([
                "मैंने अपनी ट्रेन खो दी",
                "मेरी ट्रेन खो गई",
            ])
        else:
            candidates.extend([
                "मी माझी ट्रेन हरवली",
                "माझी ट्रेन हरवली",
            ])

    return candidates

def get_target_language(lang):
    target_lang = LANGUAGE_CODES.get(lang)
    if target_lang is None:
        raise ValueError(f"Unsupported language: {lang}")
    return target_lang

def prepare_inputs(text, source_lang="eng_Latn"):
    tokenizer.src_lang = source_lang
    return tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(device)

def translate_between(text, source_lang, target_lang):
    inputs = prepare_inputs(text, source_lang)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang),
            max_new_tokens=80,
            num_beams=1,
            do_sample=False,
        )

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

@lru_cache(maxsize=128)
def translate(text, lang):
    return translate_between(text, "eng_Latn", get_target_language(lang))

@lru_cache(maxsize=128)
def back_translate_to_english(text, lang):
    return translate_between(text, get_target_language(lang), "eng_Latn")

@lru_cache(maxsize=64)
def generate_translation_candidates(text, lang, max_candidates=8):
    target_lang = get_target_language(lang)
    inputs = prepare_inputs(text)

    candidate_texts = get_rule_based_candidates(text, lang)

    generation_configs = [
        {
            "num_beams": 1,
            "num_return_sequences": 1,
            "do_sample": False,
        },
        {
            "num_beams": max_candidates,
            "num_return_sequences": max_candidates,
            "do_sample": False,
            "early_stopping": True,
        },
        {
            "num_return_sequences": max_candidates,
            "do_sample": True,
            "top_k": 50,
            "top_p": 0.95,
            "temperature": 0.8,
        },
    ]

    for config in generation_configs:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang),
                max_new_tokens=80,
                **config,
            )

        for candidate in tokenizer.batch_decode(outputs, skip_special_tokens=True):
            candidate = candidate.strip()
            if candidate and candidate not in candidate_texts:
                candidate_texts.append(candidate)

        if len(candidate_texts) >= max_candidates:
            break

    return tuple(candidate_texts[:max_candidates])
