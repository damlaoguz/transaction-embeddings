"""
Phase 3: Evaluation & Benchmarking

Evaluates transaction embeddings using:
- Unsupervised Clustering: K-Means, Spherical K-Means, DBSCAN, Agglomerative, GMM
- Supervised Classification: SVM with 5-fold cross-validation

Usage:
    python evaluation.py [--dataset DATASET] [--method METHOD]

    If no dataset/method specified, evaluates all combinations.
"""

import os
import sys
import argparse
import warnings
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize, LabelEncoder
from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC
from sklearn.model_selection import cross_validate
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score, v_measure_score,
    adjusted_mutual_info_score, homogeneity_score, completeness_score,
    calinski_harabasz_score, davies_bouldin_score,
    accuracy_score, precision_score, recall_score, f1_score
)

warnings.filterwarnings("ignore")

# Configuration
DATASETS_DIR = 'datasets'
EMBEDDINGS_DIR = 'embeddings'
RESULTS_DIR = 'results'

DATASETS = ['food', 'mushrooms', 'retail', 'snippets']
METHODS = ['word2vec', 'doc2vec_dm', 'doc2vec_dbow', 'fiat', 'mate', 'fate']

VECTOR_SIZES = [64, 128, 256]
MIN_COUNTS = [1, 2]
NEGATIVES = [5, 10]

# MATE weight configurations (w_dv, w_wv, w_meta)
MATE_WEIGHTS = [
    (0.33, 0.33, 0.33),  # Equal weights
    (0.8, 0.1, 0.1),     # Document-heavy
    (0.1, 0.8, 0.1),     # Word-heavy
    (0.1, 0.1, 0.8),     # Metadata-heavy
    (0.4, 0.4, 0.2),     # Doc+Word heavy
    (0.4, 0.2, 0.4),     # Doc+Meta heavy
    (0.2, 0.4, 0.4),     # Word+Meta heavy
    (0.5, 0.5, 0.0),     # No metadata
    (0.0, 0.1, 0.9),     # Almost all metadata
]

SVM_KERNELS = ['linear', 'rbf', 'poly']
CV_FOLDS = 5


def load_labels(dataset_name: str) -> tuple[list[str], int]:
    """Load labels from {dataset}.txt file. Returns (labels, n_classes)."""
    filepath = os.path.join(DATASETS_DIR, dataset_name, f'{dataset_name}.txt')
    labels = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                labels.append(parts[0])  # First element is the label
    n_classes = len(set(labels))
    return labels, n_classes


def load_embeddings(dataset: str, method: str, vector_size: int,
                    min_count: int, negative: int,
                    weights: tuple = None) -> np.ndarray | None:
    """Load embeddings from .npy file."""
    if method == 'mate' and weights:
        w_dv, w_wv, w_meta = weights
        filename = f"{method}_vs{vector_size}_mc{min_count}_neg{negative}_w{w_dv:.2f}_{w_wv:.2f}_{w_meta:.2f}.npy"
    else:
        filename = f"{method}_vs{vector_size}_mc{min_count}_neg{negative}.npy"

    filepath = os.path.join(EMBEDDINGS_DIR, dataset, filename)
    if os.path.exists(filepath):
        return np.load(filepath)
    return None


def sanitize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Handle NaN and Inf values in vectors."""
    if np.isnan(vectors).any() or np.isinf(vectors).any():
        vectors = np.nan_to_num(vectors)
    return vectors


def run_clustering(vectors: np.ndarray, labels: list[str], n_clusters: int) -> dict:
    """
    Run all clustering algorithms and return metrics.
    """
    vectors = sanitize_vectors(vectors)
    vectors_norm = normalize(vectors, norm='l2')

    results = []

    # 1. K-Means (standard)
    try:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        pred = kmeans.fit_predict(vectors)
        results.append(compute_clustering_metrics('KMeans', vectors, pred, labels))
    except Exception as e:
        print(f"    KMeans failed: {e}")

    # 2. Spherical K-Means (K-Means on normalized vectors)
    try:
        skmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init=10, batch_size=1024)
        pred = skmeans.fit_predict(vectors_norm)
        results.append(compute_clustering_metrics('SphericalKMeans', vectors_norm, pred, labels))
    except Exception as e:
        print(f"    SphericalKMeans failed: {e}")

    # 3. DBSCAN
    try:
        dbscan = DBSCAN(eps=0.5, min_samples=5)
        pred = dbscan.fit_predict(vectors_norm)
        n_found = len(set(pred)) - (1 if -1 in pred else 0)
        if n_found > 1:
            results.append(compute_clustering_metrics('DBSCAN', vectors_norm, pred, labels, n_found))
    except Exception as e:
        print(f"    DBSCAN failed: {e}")

    # 4. Agglomerative Clustering
    try:
        agg = AgglomerativeClustering(n_clusters=n_clusters)
        pred = agg.fit_predict(vectors_norm)
        results.append(compute_clustering_metrics('Agglomerative', vectors_norm, pred, labels))
    except Exception as e:
        print(f"    Agglomerative failed: {e}")

    # 5. GMM (full covariance)
    try:
        gmm = GaussianMixture(n_components=n_clusters, covariance_type='full', random_state=42)
        pred = gmm.fit_predict(vectors)
        results.append(compute_clustering_metrics('GMM', vectors, pred, labels))
    except Exception as e:
        print(f"    GMM failed: {e}")

    # 6. GMM with PCA + diagonal covariance (more robust)
    try:
        n_components = min(vectors.shape[0], vectors.shape[1], 32)
        if vectors.shape[1] > 32:
            pca = PCA(n_components=n_components, random_state=42)
            vectors_pca = pca.fit_transform(vectors_norm)
        else:
            vectors_pca = vectors_norm

        gmm_pca = GaussianMixture(n_components=n_clusters, covariance_type='diag', random_state=42)
        pred = gmm_pca.fit_predict(vectors_pca)
        results.append(compute_clustering_metrics('GMM_PCA_Diag', vectors_norm, pred, labels))
    except Exception as e:
        print(f"    GMM_PCA_Diag failed: {e}")

    return results


def compute_clustering_metrics(algorithm: str, vectors: np.ndarray,
                               pred_labels: np.ndarray, true_labels: list[str],
                               n_clusters_found: int = None) -> dict:
    """Compute all clustering metrics."""
    # Encode true labels
    le = LabelEncoder()
    true_encoded = le.fit_transform(true_labels)

    # Filter out noise points (label -1) for metrics that need it
    mask = pred_labels != -1
    if mask.sum() < 2:
        return None

    metrics = {
        'algorithm': algorithm,
        'n_clusters_found': n_clusters_found if n_clusters_found else len(set(pred_labels[mask])),
        'silhouette': silhouette_score(vectors[mask], pred_labels[mask]) if mask.sum() > 1 else 0,
        'ari': adjusted_rand_score(true_encoded, pred_labels),
        'v_measure': v_measure_score(true_encoded, pred_labels),
        'ami': adjusted_mutual_info_score(true_encoded, pred_labels),
        'homogeneity': homogeneity_score(true_encoded, pred_labels),
        'completeness': completeness_score(true_encoded, pred_labels),
        'calinski_harabasz': calinski_harabasz_score(vectors[mask], pred_labels[mask]) if mask.sum() > 1 else 0,
        'davies_bouldin': davies_bouldin_score(vectors[mask], pred_labels[mask]) if mask.sum() > 1 else 0,
    }
    return metrics


def run_svm(vectors: np.ndarray, labels: list[str], n_classes: int) -> list[dict]:
    """
    Run SVM classification with 5-fold cross-validation for each kernel.
    Optimized: uses LinearSVC for linear kernel, cross_validate for single-pass
    multi-metric evaluation, and n_jobs=-1 for parallelization.
    """
    vectors = sanitize_vectors(vectors)

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(labels)

    results = []
    classification_type = 'binary' if n_classes == 2 else 'multiclass'
    avg = 'binary' if n_classes == 2 else 'weighted'

    # Define scoring metrics for cross_validate (single pass)
    scoring = {
        'accuracy': 'accuracy',
        'precision': f'precision_{avg}' if n_classes > 2 else 'precision',
        'recall': f'recall_{avg}' if n_classes > 2 else 'recall',
        'f1': f'f1_{avg}' if n_classes > 2 else 'f1',
    }

    for kernel in SVM_KERNELS:
        try:
            # Use LinearSVC for linear kernel (much faster)
            if kernel == 'linear':
                svm = LinearSVC(random_state=42, dual='auto', max_iter=10000)
            else:
                svm = SVC(kernel=kernel, random_state=42, max_iter=10000)

            # Single cross_validate call computes all metrics in one pass
            cv_results = cross_validate(svm, vectors, y, cv=CV_FOLDS,
                                        scoring=scoring, n_jobs=-1)

            results.append({
                'kernel': kernel,
                'n_classes': n_classes,
                'classification_type': classification_type,
                'accuracy': cv_results['test_accuracy'].mean(),
                'accuracy_std': cv_results['test_accuracy'].std(),
                'precision': cv_results['test_precision'].mean(),
                'precision_std': cv_results['test_precision'].std(),
                'recall': cv_results['test_recall'].mean(),
                'recall_std': cv_results['test_recall'].std(),
                'f1': cv_results['test_f1'].mean(),
                'f1_std': cv_results['test_f1'].std(),
            })

        except Exception as e:
            print(f"    SVM {kernel} failed: {e}")

    return results


def evaluate_embedding(dataset: str, method: str, vector_size: int,
                       min_count: int, negative: int,
                       labels: list[str], n_classes: int,
                       results_dir: str, weights: tuple = None) -> bool:
    """Evaluate a single embedding file."""
    vectors = load_embeddings(dataset, method, vector_size, min_count, negative, weights)
    if vectors is None:
        print(f"    [SKIP] Embedding not found")
        return False

    if method == 'mate' and weights:
        w_dv, w_wv, w_meta = weights
        config_str = f"{method}_vs{vector_size}_mc{min_count}_neg{negative}_w{w_dv:.2f}_{w_wv:.2f}_{w_meta:.2f}"
    else:
        config_str = f"{method}_vs{vector_size}_mc{min_count}_neg{negative}"

    # Skip if already evaluated (check SVM results file for this dataset)
    svm_path = os.path.join(results_dir, 'svm', f'{config_str}.csv')
    if os.path.exists(svm_path):
        try:
            existing = pd.read_csv(svm_path)
            if dataset in existing['dataset'].values:
                print(f"    [SKIP] Already evaluated")
                return True
        except Exception:
            pass  # If file is corrupted or empty, re-run evaluation

    # Run clustering
    clustering_results = run_clustering(vectors, labels, n_classes)
    if clustering_results:
        df_clust = pd.DataFrame([r for r in clustering_results if r])
        df_clust['method'] = method
        df_clust['vector_size'] = vector_size
        df_clust['min_count'] = min_count
        df_clust['negative'] = negative
        df_clust['dataset'] = dataset
        if method == 'mate' and weights:
            df_clust['w_dv'] = weights[0]
            df_clust['w_wv'] = weights[1]
            df_clust['w_meta'] = weights[2]

        clust_path = os.path.join(results_dir, 'clustering', f'{config_str}.csv')
        write_header = not os.path.exists(clust_path)
        df_clust.to_csv(clust_path, mode='a', index=False, header=write_header)
        print(f"    [APPENDED] {clust_path}")

    # Run SVM
    svm_results = run_svm(vectors, labels, n_classes)
    if svm_results:
        df_svm = pd.DataFrame(svm_results)
        df_svm['method'] = method
        df_svm['embedding_dim'] = vector_size
        df_svm['min_count'] = min_count
        df_svm['negative'] = negative
        df_svm['dataset'] = dataset
        if method == 'mate' and weights:
            df_svm['w_dv'] = weights[0]
            df_svm['w_wv'] = weights[1]
            df_svm['w_meta'] = weights[2]

        svm_path = os.path.join(results_dir, 'svm', f'{config_str}.csv')
        write_header = not os.path.exists(svm_path)
        df_svm.to_csv(svm_path, mode='a', index=False, header=write_header)
        print(f"    [APPENDED] {svm_path}")

    return True


def process_dataset(dataset: str, methods: list[str], results_dir: str):
    """Process all evaluations for a dataset."""
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset}")
    print('='*60)

    # Load labels
    labels, n_classes = load_labels(dataset)
    print(f"  Loaded {len(labels)} labels, {n_classes} classes")

    # Create output directories
    os.makedirs(os.path.join(results_dir, 'clustering'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'svm'), exist_ok=True)

    # Calculate total combinations
    base_combos = len(VECTOR_SIZES) * len(MIN_COUNTS) * len(NEGATIVES)
    total = 0
    for method in methods:
        if method == 'mate':
            total += base_combos * len(MATE_WEIGHTS)
        else:
            total += base_combos

    count = 0

    for method in methods:
        for vs, mc, neg in product(VECTOR_SIZES, MIN_COUNTS, NEGATIVES):
            if method == 'mate':
                # MATE: iterate over all weight configurations
                for weights in MATE_WEIGHTS:
                    count += 1
                    print(f"\n[{count}/{total}] {method} (vs={vs}, mc={mc}, neg={neg}, w={weights})")
                    evaluate_embedding(dataset, method, vs, mc, neg, labels, n_classes, results_dir, weights)
            else:
                count += 1
                print(f"\n[{count}/{total}] {method} (vs={vs}, mc={mc}, neg={neg})")
                evaluate_embedding(dataset, method, vs, mc, neg, labels, n_classes, results_dir)


def main():
    parser = argparse.ArgumentParser(description='Evaluate transaction embeddings')
    parser.add_argument('--dataset', type=str, choices=DATASETS,
                        help='Evaluate specific dataset (default: all)')
    parser.add_argument('--method', type=str, choices=METHODS,
                        help='Evaluate specific method (default: all)')
    parser.add_argument('--resume', type=str,
                        help='Resume from existing results directory (skips already evaluated)')
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else DATASETS
    methods = [args.method] if args.method else METHODS

    # Use existing directory if resuming, otherwise create new timestamped one
    if args.resume:
        results_dir = args.resume
        if not os.path.exists(results_dir):
            print(f"Error: Resume directory not found: {results_dir}")
            sys.exit(1)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        results_dir = os.path.join(RESULTS_DIR, timestamp)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'clustering'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'svm'), exist_ok=True)

    print("Phase 3: Evaluation & Benchmarking")
    print(f"Datasets: {datasets}")
    print(f"Methods: {methods}")
    print(f"Results directory: {results_dir}")

    for dataset in datasets:
        process_dataset(dataset, methods, results_dir)

    print("\n" + "="*60)
    print(f"Evaluation complete! Results saved to: {results_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
