from pathlib import Path
import csv
from datetime import datetime
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from translator import (
    back_translate_to_english,
    generate_translation_candidates,
    get_rule_based_candidates,
    translate,
)
from quality_estimator import (
    build_candidate_features,
    candidate_semantic_scores,
    detect_error_words,
    semantic_similarity,
)
from model import BiLSTMModel
import torch
import time

app = FastAPI()
BASE_DIR = Path(__file__).resolve().parent
FEEDBACK_PATH = BASE_DIR / "feedback.csv"
OPTIMIZE_BELOW_SCORE = 0.8
TARGET_OPTIMIZED_SCORE = 0.9
SEMANTIC_TARGET_SCORE = 0.9
MAX_OPTIMIZATION_CANDIDATES = 8
RICH_MODEL_PATH = BASE_DIR / "bilstm_model_v2.pth"
LEGACY_MODEL_PATH = BASE_DIR / "bilstm_model.pth"
QUALITY_MODEL_CACHE = {}
allowed_origins = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"name": "DeepQE-Opt API", "status": "running"}

@app.get("/health")
def health():
    return {"status": "ok"}

def get_status(score):
    if score > 0.7:
        return "Good"
    if score > 0.4:
        return "Medium"
    return "Poor"

def resolve_quality_model_config(lang):
    language_model_path = BASE_DIR / f"bilstm_model_v2_{lang}.pth"

    if language_model_path.exists():
        return language_model_path, 1536, "rich", f"v2-{lang}"

    if RICH_MODEL_PATH.exists():
        return RICH_MODEL_PATH, 1536, "rich", "v2"

    return LEGACY_MODEL_PATH, 384, "legacy", "legacy"

def get_quality_model(lang):
    model_path, input_size, feature_mode, model_version = resolve_quality_model_config(lang)
    cache_key = str(model_path)

    if cache_key not in QUALITY_MODEL_CACHE:
        quality_model = BiLSTMModel(input_size=input_size)
        quality_model.load_state_dict(torch.load(model_path, map_location="cpu"))
        quality_model.eval()
        QUALITY_MODEL_CACHE[cache_key] = quality_model

    return QUALITY_MODEL_CACHE[cache_key], feature_mode, model_version

def score_translations(source, translations, lang):
    quality_model, feature_mode, _ = get_quality_model(lang)
    features = build_candidate_features(source, translations, feature_mode)
    inp = torch.tensor(features, dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        scores = quality_model(inp).squeeze(-1).tolist()

    return scores if isinstance(scores, list) else [scores]

def clamp_score(score):
    return max(0.0, min(1.0, float(score)))

def should_prioritize_rule_candidate(translation):
    known_issues = [
        "माझा ट्रेन",
        "गमावला",
        "अपना ट्रेन",
        "ट्रेन को याद",
        "याद कर",
    ]
    return any(issue in translation for issue in known_issues)

def evaluate_candidates(source, lang, candidates):
    model_scores = score_translations(source, candidates, lang)
    direct_semantic_scores = candidate_semantic_scores(source, candidates)
    evaluations = []

    for candidate, model_score, direct_semantic_score in zip(candidates, model_scores, direct_semantic_scores):
        try:
            back_translation = back_translate_to_english(candidate, lang)
            back_translation_score = semantic_similarity(source, back_translation)
        except Exception:
            back_translation = ""
            back_translation_score = direct_semantic_score

        semantic_preservation_score = clamp_score(
            (0.65 * back_translation_score) + (0.35 * direct_semantic_score)
        )
        quality_score = clamp_score((0.75 * semantic_preservation_score) + (0.25 * model_score))

        evaluations.append({
            "translation": candidate,
            "quality_score": quality_score,
            "semantic_preservation_score": semantic_preservation_score,
            "direct_semantic_score": clamp_score(direct_semantic_score),
            "model_score": clamp_score(model_score),
            "back_translation": back_translation,
            "back_translation_score": clamp_score(back_translation_score),
        })

    return evaluations

def optimize_translation(source, lang, translation, original_evaluation):
    rule_candidates = get_rule_based_candidates(source, lang)
    has_rule_candidates = bool(rule_candidates)

    if (
        original_evaluation["semantic_preservation_score"] >= SEMANTIC_TARGET_SCORE
        and original_evaluation["quality_score"] >= OPTIMIZE_BELOW_SCORE
        and not has_rule_candidates
    ):
        return {
            "translation": translation,
            "quality_score": original_evaluation["quality_score"],
            "semantic_preservation_score": original_evaluation["semantic_preservation_score"],
            "direct_semantic_score": original_evaluation["direct_semantic_score"],
            "model_score": original_evaluation["model_score"],
            "back_translation": original_evaluation["back_translation"],
            "back_translation_score": original_evaluation["back_translation_score"],
            "optimized": False,
            "candidates_checked": 1,
            "used_rule_candidates": False,
            "candidate_scores": [original_evaluation],
        }

    candidates = [translation]
    candidates.extend(generate_translation_candidates(source, lang, MAX_OPTIMIZATION_CANDIDATES))
    candidates = list(dict.fromkeys(candidates))

    evaluations = evaluate_candidates(source, lang, candidates)
    best_index = max(
        range(len(evaluations)),
        key=lambda index: (
            evaluations[index]["semantic_preservation_score"],
            evaluations[index]["quality_score"],
        ),
    )

    if has_rule_candidates and should_prioritize_rule_candidate(translation):
        best_index = candidates.index(rule_candidates[0])

    best = evaluations[best_index]

    return {
        "translation": best["translation"],
        "quality_score": best["quality_score"],
        "semantic_preservation_score": best["semantic_preservation_score"],
        "direct_semantic_score": best["direct_semantic_score"],
        "model_score": best["model_score"],
        "back_translation": best["back_translation"],
        "back_translation_score": best["back_translation_score"],
        "optimized": best["translation"] != translation,
        "candidates_checked": len(candidates),
        "used_rule_candidates": has_rule_candidates,
        "candidate_scores": evaluations,
    }

@app.post("/translate")
def translate_text(data: dict):

    start = time.time()

    text = data.get("text", "").strip()
    lang = data.get("language")

    if not text:
        raise HTTPException(status_code=400, detail="Text is required")

    try:
        translation = translate(text, lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    original_model_score = clamp_score(score_translations(text, [translation], lang)[0])
    original_direct_semantic_score = candidate_semantic_scores(text, [translation])[0]
    needs_deep_check = (
        original_model_score < OPTIMIZE_BELOW_SCORE
        or original_direct_semantic_score < SEMANTIC_TARGET_SCORE
        or bool(get_rule_based_candidates(text, lang))
    )

    if needs_deep_check:
        original_evaluation = evaluate_candidates(text, lang, [translation])[0]
    else:
        original_evaluation = {
            "translation": translation,
            "quality_score": original_model_score,
            "semantic_preservation_score": original_direct_semantic_score,
            "direct_semantic_score": original_direct_semantic_score,
            "model_score": original_model_score,
            "back_translation": "",
            "back_translation_score": original_direct_semantic_score,
        }

    optimized_result = optimize_translation(text, lang, translation, original_evaluation)

    final_translation = optimized_result["translation"]
    final_score = optimized_result["quality_score"]
    status = get_status(final_score)
    errors = detect_error_words(text, final_translation)
    _, _, model_version = get_quality_model(lang)

    end = time.time()

    return {
        "translation": final_translation,
        "quality_score": round(final_score, 3),
        "status": status,
        "errors": errors,
        "response_time": round(end - start, 2),
        "optimized": optimized_result["optimized"],
        "optimization_applied": (
            original_evaluation["semantic_preservation_score"] < SEMANTIC_TARGET_SCORE
            or original_evaluation["quality_score"] < OPTIMIZE_BELOW_SCORE
            or optimized_result.get("used_rule_candidates", False)
        ),
        "target_score": TARGET_OPTIMIZED_SCORE,
        "semantic_target_score": SEMANTIC_TARGET_SCORE,
        "target_reached": optimized_result["semantic_preservation_score"] >= SEMANTIC_TARGET_SCORE,
        "score_improvement": round(final_score - original_evaluation["quality_score"], 3),
        "semantic_improvement": round(
            optimized_result["semantic_preservation_score"] - original_evaluation["semantic_preservation_score"],
            3,
        ),
        "original_translation": translation,
        "original_quality_score": round(original_evaluation["quality_score"], 3),
        "original_semantic_preservation_score": round(original_evaluation["semantic_preservation_score"], 3),
        "original_direct_semantic_score": round(original_evaluation["direct_semantic_score"], 3),
        "original_model_score": round(original_evaluation["model_score"], 3),
        "original_back_translation": original_evaluation["back_translation"],
        "original_back_translation_score": round(original_evaluation["back_translation_score"], 3),
        "semantic_preservation_score": round(optimized_result["semantic_preservation_score"], 3),
        "direct_semantic_score": round(optimized_result["direct_semantic_score"], 3),
        "model_score": round(optimized_result["model_score"], 3),
        "back_translation": optimized_result["back_translation"],
        "back_translation_score": round(optimized_result["back_translation_score"], 3),
        "candidates_checked": optimized_result["candidates_checked"],
        "candidate_scores": [
            {
                "translation": candidate["translation"],
                "quality_score": round(candidate["quality_score"], 3),
                "semantic_preservation_score": round(candidate["semantic_preservation_score"], 3),
                "direct_semantic_score": round(candidate["direct_semantic_score"], 3),
                "model_score": round(candidate["model_score"], 3),
                "back_translation": candidate["back_translation"],
                "back_translation_score": round(candidate["back_translation_score"], 3),
            }
            for candidate in optimized_result["candidate_scores"]
        ],
        "model_version": model_version,
    }

@app.post("/feedback")
def save_feedback(data: dict):
    required_fields = ["source", "language", "rating"]
    missing_fields = [field for field in required_fields if not data.get(field)]

    if missing_fields:
        raise HTTPException(status_code=400, detail=f"Missing fields: {', '.join(missing_fields)}")

    row = {
        "created_at": datetime.utcnow().isoformat(),
        "source": data.get("source", "").strip(),
        "language": data.get("language", "").strip(),
        "original_translation": data.get("original_translation", "").strip(),
        "optimized_translation": data.get("optimized_translation", "").strip(),
        "corrected_translation": data.get("corrected_translation", "").strip(),
        "rating": data.get("rating", "").strip(),
        "quality_score": data.get("quality_score", ""),
    }

    write_header = not FEEDBACK_PATH.exists()
    with FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as feedback_file:
        writer = csv.DictWriter(feedback_file, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    return {"saved": True}
