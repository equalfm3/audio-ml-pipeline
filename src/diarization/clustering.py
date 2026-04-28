"""Agglomerative clustering for speaker diarization.

Groups speaker embeddings into clusters using hierarchical agglomerative
clustering with cosine distance. Supports both fixed and automatic
speaker count estimation using silhouette scoring.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ClusterConfig:
    """Configuration for speaker clustering.

    Args:
        min_speakers: Minimum number of speakers to consider.
        max_speakers: Maximum number of speakers to consider.
        threshold: Distance threshold for stopping (if num_speakers unknown).
        metric: Distance metric ('cosine' or 'euclidean').
        linkage: Linkage criterion ('average', 'complete', 'single').
    """

    min_speakers: int = 2
    max_speakers: int = 10
    threshold: float = 0.5
    metric: str = "cosine"
    linkage: str = "average"


@dataclass
class DiarizationResult:
    """Result of speaker diarization.

    Args:
        labels: Cluster label for each segment.
        num_speakers: Estimated number of speakers.
        segments: List of (start_sec, end_sec, speaker_id) tuples.
        silhouette_score: Clustering quality score (-1 to 1).
    """

    labels: list[int]
    num_speakers: int
    segments: list[tuple[float, float, int]] = field(default_factory=list)
    silhouette_score: float = 0.0


def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine distance matrix.

    Args:
        embeddings: Embedding matrix of shape (n, dim).

    Returns:
        Distance matrix of shape (n, n) with values in [0, 2].
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    normalized = embeddings / norms
    similarity = normalized @ normalized.T
    similarity = np.clip(similarity, -1.0, 1.0)
    return 1.0 - similarity


def euclidean_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix.

    Args:
        embeddings: Embedding matrix of shape (n, dim).

    Returns:
        Distance matrix of shape (n, n).
    """
    sq_norms = np.sum(embeddings ** 2, axis=1)
    distances = sq_norms[:, None] + sq_norms[None, :] - 2 * embeddings @ embeddings.T
    return np.sqrt(np.maximum(distances, 0.0))


def compute_silhouette_score(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Compute the silhouette score for a clustering.

    Measures how similar each point is to its own cluster compared to
    the nearest other cluster. Values range from -1 (bad) to 1 (good).

    Args:
        distance_matrix: Pairwise distance matrix of shape (n, n).
        labels: Cluster labels of shape (n,).

    Returns:
        Mean silhouette score.
    """
    n = len(labels)
    unique_labels = np.unique(labels)

    if len(unique_labels) < 2 or len(unique_labels) >= n:
        return 0.0

    silhouettes = np.zeros(n)
    for i in range(n):
        same_cluster = labels == labels[i]
        same_cluster[i] = False

        if np.sum(same_cluster) == 0:
            silhouettes[i] = 0.0
            continue

        a_i = np.mean(distance_matrix[i, same_cluster])

        b_i = np.inf
        for label in unique_labels:
            if label == labels[i]:
                continue
            other_cluster = labels == label
            if np.sum(other_cluster) > 0:
                mean_dist = np.mean(distance_matrix[i, other_cluster])
                b_i = min(b_i, mean_dist)

        if b_i == np.inf:
            silhouettes[i] = 0.0
        else:
            silhouettes[i] = (b_i - a_i) / max(a_i, b_i)

    return float(np.mean(silhouettes))


def agglomerative_cluster(
    embeddings: np.ndarray,
    config: Optional[ClusterConfig] = None,
    num_speakers: Optional[int] = None,
) -> DiarizationResult:
    """Perform agglomerative hierarchical clustering on speaker embeddings.

    Iteratively merges the closest pair of clusters until the desired
    number of speakers is reached or the distance threshold is exceeded.

    Args:
        embeddings: Speaker embeddings of shape (n, dim).
        config: Clustering configuration.
        num_speakers: Fixed number of speakers (overrides auto-detection).

    Returns:
        Diarization result with cluster labels and metadata.
    """
    if config is None:
        config = ClusterConfig()

    n = embeddings.shape[0]
    if n <= 1:
        return DiarizationResult(labels=[0] * n, num_speakers=1)

    if config.metric == "euclidean":
        dist_matrix = euclidean_distance_matrix(embeddings)
    else:
        dist_matrix = cosine_distance_matrix(embeddings)

    labels = np.arange(n)
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    next_label = n

    merge_history: list[tuple[int, int, float, np.ndarray]] = []

    while len(clusters) > 1:
        min_dist = np.inf
        merge_a, merge_b = -1, -1

        cluster_ids = sorted(clusters.keys())
        for i_idx in range(len(cluster_ids)):
            for j_idx in range(i_idx + 1, len(cluster_ids)):
                ci, cj = cluster_ids[i_idx], cluster_ids[j_idx]
                dist = _linkage_distance(
                    clusters[ci], clusters[cj], dist_matrix, config.linkage
                )
                if dist < min_dist:
                    min_dist = dist
                    merge_a, merge_b = ci, cj

        if num_speakers is not None and len(clusters) <= num_speakers:
            break

        if num_speakers is None and min_dist > config.threshold:
            break

        new_cluster = clusters[merge_a] + clusters[merge_b]
        for idx in new_cluster:
            labels[idx] = next_label

        merge_history.append((merge_a, merge_b, min_dist, labels.copy()))

        clusters[next_label] = new_cluster
        del clusters[merge_a]
        del clusters[merge_b]
        next_label += 1

    unique_labels = np.unique(labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}
    final_labels = [label_map[l] for l in labels]

    if num_speakers is not None and len(unique_labels) > num_speakers:
        best_labels = final_labels
        best_score = -1.0
        for _, _, _, hist_labels in merge_history:
            ul = np.unique(hist_labels)
            if len(ul) == num_speakers:
                lm = {old: new for new, old in enumerate(ul)}
                candidate = np.array([lm[l] for l in hist_labels])
                score = compute_silhouette_score(dist_matrix, candidate)
                if score > best_score:
                    best_score = score
                    best_labels = candidate.tolist()
        final_labels = best_labels

    sil_score = compute_silhouette_score(dist_matrix, np.array(final_labels))

    return DiarizationResult(
        labels=final_labels,
        num_speakers=len(set(final_labels)),
        silhouette_score=sil_score,
    )


def _linkage_distance(
    cluster_a: list[int],
    cluster_b: list[int],
    dist_matrix: np.ndarray,
    linkage: str,
) -> float:
    """Compute distance between two clusters using the specified linkage.

    Args:
        cluster_a: Indices of points in cluster A.
        cluster_b: Indices of points in cluster B.
        dist_matrix: Pairwise distance matrix.
        linkage: Linkage criterion.

    Returns:
        Inter-cluster distance.
    """
    distances = []
    for i in cluster_a:
        for j in cluster_b:
            distances.append(dist_matrix[i, j])

    if linkage == "single":
        return float(np.min(distances))
    elif linkage == "complete":
        return float(np.max(distances))
    else:
        return float(np.mean(distances))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Speaker clustering demo")
    parser.add_argument("--num-segments", type=int, default=20, help="Number of segments")
    parser.add_argument("--num-speakers", type=int, default=3, help="True number of speakers")
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding dimension")
    args = parser.parse_args()

    np.random.seed(42)
    n_spk = args.num_speakers
    n_seg = args.num_segments
    dim = args.embedding_dim

    centroids = np.random.randn(n_spk, dim)
    centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)

    embeddings = []
    true_labels = []
    for i in range(n_seg):
        spk = i % n_spk
        emb = centroids[spk] + 0.1 * np.random.randn(dim)
        emb = emb / np.linalg.norm(emb)
        embeddings.append(emb)
        true_labels.append(spk)

    embeddings_arr = np.stack(embeddings)

    config = ClusterConfig(min_speakers=2, max_speakers=6)
    result = agglomerative_cluster(embeddings_arr, config, num_speakers=n_spk)

    print(f"Segments: {n_seg}, True speakers: {n_spk}")
    print(f"Detected speakers: {result.num_speakers}")
    print(f"Silhouette score: {result.silhouette_score:.3f}")
    print(f"Labels: {result.labels}")

    correct = sum(1 for a, b in zip(true_labels, result.labels) if a == b)
    print(f"Label agreement: {correct}/{n_seg} (note: labels may be permuted)")
