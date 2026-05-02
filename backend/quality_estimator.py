from sentence_transformers import SentenceTransformer
import numpy as np

# REQUIRED MODEL (as per your constraint)
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

def get_embeddings(text1, text2):
    emb1, emb2 = model.encode([text1, text2], convert_to_numpy=True)
    return emb1, emb2

def get_candidate_embeddings(source, translations):
    embeddings = model.encode([source, *translations], convert_to_numpy=True)
    return embeddings[0], embeddings[1:]

def cosine_similarity(embedding1, embedding2):
    denominator = np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
    if denominator == 0:
        return 0.0
    return float(np.dot(embedding1, embedding2) / denominator)

def semantic_similarity(text1, text2):
    emb1, emb2 = get_embeddings(text1, text2)
    return max(0.0, min(1.0, (cosine_similarity(emb1, emb2) + 1.0) / 2.0))

def candidate_semantic_scores(source, translations):
    source_embedding, translation_embeddings = get_candidate_embeddings(source, translations)
    return [
        max(0.0, min(1.0, (cosine_similarity(source_embedding, translation_embedding) + 1.0) / 2.0))
        for translation_embedding in translation_embeddings
    ]

def build_quality_feature(source_embedding, translation_embedding):
    return np.concatenate([
        source_embedding,
        translation_embedding,
        np.abs(source_embedding - translation_embedding),
        source_embedding * translation_embedding,
    ])

def build_candidate_features(source, translations, feature_mode="rich"):
    source_embedding, translation_embeddings = get_candidate_embeddings(source, translations)

    if feature_mode == "legacy":
        return source_embedding - translation_embeddings

    return np.array([
        build_quality_feature(source_embedding, translation_embedding)
        for translation_embedding in translation_embeddings
    ])


# 🔥 Better error detection (slightly improved)
def detect_error_words(source, translation):
    source_words = set(source.lower().split())
    trans_words = translation.split()

    errors = []
    for word in trans_words:
        if word.lower() not in source_words:
            errors.append(word)

    return errors
