"""Pre-download all ML models so Docker startup is instant."""

from sentence_transformers import SentenceTransformer, CrossEncoder

MODELS = [
    ("SentenceTransformer", "all-MiniLM-L6-v2"),
    ("CrossEncoder", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    ("CrossEncoder", "cross-encoder/nli-deberta-v3-base"),
]


def main() -> None:
    """Download and cache each model."""
    for model_type, name in MODELS:
        print(f"Downloading {model_type}: {name}")
        if model_type == "SentenceTransformer":
            SentenceTransformer(name)
        else:
            CrossEncoder(name)
        print(f"  Done: {name}")


if __name__ == "__main__":
    main()
