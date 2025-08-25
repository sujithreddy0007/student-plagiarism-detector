from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def cluster_by_similarity(ids, X, similarity_threshold=0.75):
    """
    Cluster documents based on cosine similarity.
    Args:
        ids: list of student IDs (strings)
        X: document embeddings (numpy array)
        similarity_threshold: float, 0..1, minimum similarity to be in the same group
    Returns:
        List of groups, each group is a list of student IDs
    """
    n = len(ids)
    if n == 0:
        return []

    sim_matrix = cosine_similarity(X)
    visited = set()
    groups = []

    for i in range(n):
        if i in visited:
            continue
        # start a new group
        group = [ids[i]]
        visited.add(i)

        for j in range(i + 1, n):
            if j not in visited and sim_matrix[i][j] >= similarity_threshold:
                group.append(ids[j])
                visited.add(j)

        groups.append(group)

    return groups
