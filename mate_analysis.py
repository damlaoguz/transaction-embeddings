"""
MATE weight sensitivity analysis.
Analyzes how clustering and SVM scores change as meta-matrix weight increases.

Averages across all parameter combinations (vs, mc, neg) for each weight config.
Uses KMeans for clustering and linear kernel for SVM.

Weight configurations (increasing meta-matrix weight):
  (0.5, 0.5, 0.0), (0.1, 0.8, 0.1), (0.4, 0.4, 0.2), (0.33, 0.33, 0.33),
  (0.2, 0.4, 0.4), (0.1, 0.1, 0.8), (0.0, 0.1, 0.9)

Output: 4 datasets × 7 weight configs = 28 rows, grouped by dataset
Each metric has mean, median, and std columns.
"""

import numpy as np
import pandas as pd
from pathlib import Path


# Weight configurations in order of increasing meta-matrix weight
WEIGHT_CONFIGS = [
    (0.5, 0.5, 0.0),
    (0.1, 0.8, 0.1),
    (0.4, 0.4, 0.2),
    (0.33, 0.33, 0.33),
    (0.2, 0.4, 0.4),
    (0.1, 0.1, 0.8),
    (0.0, 0.1, 0.9),
]

DATASETS = ['food', 'mushrooms', 'retail', 'snippets']

# Parameter grid to average over
VECTOR_SIZES = [64, 128, 256]
MIN_COUNTS = [1, 2]
NEGATIVES = [5, 10]

# Fixed algorithm/kernel
CLUSTERING_ALGORITHM = 'KMeans'
SVM_KERNEL = 'linear'


def weight_to_str(w):
    """Convert weight tuple to filename format string."""
    return f"{w[0]:.2f}_{w[1]:.2f}_{w[2]:.2f}"


def weight_to_display(w):
    """Convert weight tuple to display format."""
    return f"({w[0]}, {w[1]}, {w[2]})"


def get_mate_filename(vs, mc, neg, weights):
    """Generate MATE filename for given parameters and weights."""
    w_str = weight_to_str(weights)
    return f"mate_vs{vs}_mc{mc}_neg{neg}_w{w_str}.csv"


def get_score(df, dataset, metric, filter_col, filter_val):
    """Get score for a specific dataset and algorithm/kernel."""
    subset = df[(df['dataset'] == dataset) & (df[filter_col] == filter_val)]
    if subset.empty or subset[metric].isna().all():
        return None
    return subset[metric].values[0]


def load_file(directory, filename):
    """Load CSV file, return empty DataFrame if not found."""
    filepath = directory / filename
    if filepath.exists():
        return pd.read_csv(filepath)
    return pd.DataFrame()


def compute_stats(values):
    """Compute mean, median, std for a list of values (ignoring None)."""
    valid = [v for v in values if v is not None]
    if not valid:
        return None, None, None
    return np.mean(valid), np.median(valid), np.std(valid)


def main():
    results_dir = Path('results/20251216_001649')
    clustering_dir = results_dir / 'clustering'
    svm_dir = results_dir / 'svm'

    # Build rows grouped by dataset first
    rows = []
    for dataset in DATASETS:
        for weights in WEIGHT_CONFIGS:
            weight_str = weight_to_display(weights)

            # Collect scores across all parameter combinations
            silhouette_scores = []
            ari_scores = []
            acc_scores = []
            f1_scores = []

            for vs in VECTOR_SIZES:
                for mc in MIN_COUNTS:
                    for neg in NEGATIVES:
                        filename = get_mate_filename(vs, mc, neg, weights)

                        # Clustering metrics
                        df_clust = load_file(clustering_dir, filename)
                        if not df_clust.empty:
                            sil = get_score(df_clust, dataset, 'silhouette', 'algorithm', CLUSTERING_ALGORITHM)
                            ari = get_score(df_clust, dataset, 'ari', 'algorithm', CLUSTERING_ALGORITHM)
                            silhouette_scores.append(sil)
                            ari_scores.append(ari)

                        # SVM metrics
                        df_svm = load_file(svm_dir, filename)
                        if not df_svm.empty:
                            acc = get_score(df_svm, dataset, 'accuracy', 'kernel', SVM_KERNEL)
                            f1 = get_score(df_svm, dataset, 'f1', 'kernel', SVM_KERNEL)
                            acc_scores.append(acc)
                            f1_scores.append(f1)

            # Compute statistics
            sil_mean, sil_median, sil_std = compute_stats(silhouette_scores)
            ari_mean, ari_median, ari_std = compute_stats(ari_scores)
            acc_mean, acc_median, acc_std = compute_stats(acc_scores)
            f1_mean, f1_median, f1_std = compute_stats(f1_scores)

            rows.append({
                'dataset': dataset,
                'weight': weight_str,
                'silhouette_mean': sil_mean,
                'silhouette_median': sil_median,
                'silhouette_std': sil_std,
                'ari_mean': ari_mean,
                'ari_median': ari_median,
                'ari_std': ari_std,
                'acc_mean': acc_mean,
                'acc_median': acc_median,
                'acc_std': acc_std,
                'f1_mean': f1_mean,
                'f1_median': f1_median,
                'f1_std': f1_std,
            })

    # Create DataFrame and save
    df = pd.DataFrame(rows)

    # Save to best directory
    best_dir = results_dir / 'best'
    best_dir.mkdir(exist_ok=True)
    output_file = best_dir / 'mate_weight_analysis.csv'
    df.to_csv(output_file, index=False)

    print(f"MATE Weight Analysis (averaged over {len(VECTOR_SIZES)*len(MIN_COUNTS)*len(NEGATIVES)} param combos)")
    print(f"Clustering: {CLUSTERING_ALGORITHM}, SVM: {SVM_KERNEL}")
    print(f"Saved to: {output_file}")
    print(f"\n{len(df)} rows (4 datasets × 7 weight configs)")
    print("\n" + "="*100)

    # Print a simplified view for console
    simple_cols = ['dataset', 'weight', 'silhouette_mean', 'ari_mean', 'acc_mean', 'f1_mean']
    print("Mean values:")
    print(df[simple_cols].to_string(index=False))


if __name__ == '__main__':
    main()
