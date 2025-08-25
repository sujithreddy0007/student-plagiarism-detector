from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

def embed_texts(texts: List[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    model = SentenceTransformer(model_name)
    # normalize=True -> cosine similarity = dot product
    vecs = model.encode(texts, normalize_embeddings=True)
    return np.asarray(vecs)
