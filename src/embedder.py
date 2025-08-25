from sklearn.feature_extraction.text import TfidfVectorizer

def embed_texts(texts, model_name="tfidf"):
    """
    Embed texts using the specified model.
    Supported: 'tfidf', 'all-MiniLM-L6-v2'
    """
    if not texts:
        return []

    # Option 1: TF-IDF
    if model_name.lower() == "tfidf":
        vectorizer = TfidfVectorizer(stop_words="english")
        return vectorizer.fit_transform(texts).toarray()

    # Option 2: SentenceTransformers
    if model_name == "all-MiniLM-L6-v2":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(texts)

    raise ValueError(f"❌ Unsupported embedding model: {model_name}")
