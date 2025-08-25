from typing import Dict, List
import numpy as np
from sklearn.cluster import AgglomerativeClustering

def cluster_by_similarity(
    ids: List[str],
    embeddings: np.ndarray,
    similarity_threshold: float = 0.75
) -> Dict[int, List[str]]:
    """
    Agglomerative clustering with cosine distance.
    distance = 1 - similarity -> threshold on distance
    """
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=1 - similarity_threshold,
        linkage="average",
        metric="cosine",   # modern sklearn uses 'metric' instead of deprecated 'affinity'
        compute_full_tree=True,
    )
    labels = clustering.fit_predict(embeddings)

    groups: Dict[int, List[str]] = {}
    for sid, lab in zip(ids, labels):
        groups.setdefault(int(lab), []).append(sid)

    # Renumber clusters 1..k in display order
    remap = {old: i+1 for i, old in enumerate(sorted(groups))}
    return {remap[k]: sorted(v) for k, v in groups.items()}
