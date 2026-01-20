"""
Find the best configuration for each metric across all parameter sweep files.
Generates best_*.csv files showing the best score per (method, dataset) pair.

Output: 6 methods × 4 datasets = 24 rows per metric file.
"""

import re
import pandas as pd
from pathlib import Path


def extract_method(filename):
    """Extract the base method name from filename (e.g., 'mate', 'fiat', 'doc2vec_dbow')."""
    name = filename.replace('.csv', '')
    # Match method name before _vs (vector size parameter)
    match = re.match(r'^(.+?)_vs\d+', name)
    if match:
        return match.group(1)
    return name


def get_config_name(filename):
    """Extract configuration name from filename (remove .csv extension)."""
    return filename.replace('.csv', '')


def find_best_clustering(results_dir, metric):
    """
    Find best clustering configuration for each (method, dataset) pair.
    Aggregates across all clustering algorithms to find the single best.

    Args:
        results_dir: Path to the results directory containing clustering folder
        metric: 'silhouette' or 'ari'

    Returns:
        DataFrame with best configuration for each method-dataset pair (24 rows)
    """
    clustering_dir = Path(results_dir) / 'clustering'

    # Dictionary: (method, dataset) -> (config, score, algorithm, row_data)
    best_results = {}

    for csv_file in clustering_dir.glob('*.csv'):
        config_name = get_config_name(csv_file.name)
        method = extract_method(csv_file.name)
        df = pd.read_csv(csv_file)

        for _, row in df.iterrows():
            key = (method, row['dataset'])
            score = row[metric]

            # Skip NaN values
            if pd.isna(score):
                continue

            if key not in best_results or score > best_results[key][1]:
                best_results[key] = (config_name, score, row['algorithm'], row)

    # Build output DataFrame
    rows = []
    for (method, dataset), (config, score, algorithm, row_data) in best_results.items():
        rows.append({
            'method': method,
            'dataset': dataset,
            'best_config': config,
            'best_algorithm': algorithm,
            metric: score,
        })

    result_df = pd.DataFrame(rows)
    # Sort by method then dataset for readability
    result_df = result_df.sort_values(['method', 'dataset']).reset_index(drop=True)

    return result_df


def find_best_svm(results_dir, metric):
    """
    Find best SVM configuration for each (method, dataset) pair.
    Aggregates across all kernels to find the single best.

    Args:
        results_dir: Path to the results directory containing svm folder
        metric: 'accuracy' or 'f1'

    Returns:
        DataFrame with best configuration for each method-dataset pair (24 rows)
    """
    svm_dir = Path(results_dir) / 'svm'

    # Dictionary: (method, dataset) -> (config, score, kernel, row_data)
    best_results = {}

    for csv_file in svm_dir.glob('*.csv'):
        config_name = get_config_name(csv_file.name)
        method = extract_method(csv_file.name)
        df = pd.read_csv(csv_file)

        for _, row in df.iterrows():
            key = (method, row['dataset'])
            score = row[metric]

            # Skip NaN values
            if pd.isna(score):
                continue

            if key not in best_results or score > best_results[key][1]:
                best_results[key] = (config_name, score, row['kernel'], row)

    # Build output DataFrame
    rows = []
    for (method, dataset), (config, score, kernel, row_data) in best_results.items():
        rows.append({
            'method': method,
            'dataset': dataset,
            'best_config': config,
            'best_kernel': kernel,
            metric: score,
        })

    result_df = pd.DataFrame(rows)
    # Sort by method then dataset for readability
    result_df = result_df.sort_values(['method', 'dataset']).reset_index(drop=True)

    return result_df


def main():
    # Results directory
    results_dir = Path('results/20251216_001649')

    # Create best output directory
    best_dir = results_dir / 'best'
    best_dir.mkdir(exist_ok=True)

    print("Finding best configurations per (method, dataset)...")

    # Clustering metrics
    print("\nProcessing clustering silhouette...")
    df_silhouette = find_best_clustering(results_dir, 'silhouette')
    df_silhouette.to_csv(best_dir / 'best_clustering_silhouette.csv', index=False)
    print(f"  Saved {len(df_silhouette)} rows to best_clustering_silhouette.csv")

    print("\nProcessing clustering ARI...")
    df_ari = find_best_clustering(results_dir, 'ari')
    df_ari.to_csv(best_dir / 'best_clustering_ari.csv', index=False)
    print(f"  Saved {len(df_ari)} rows to best_clustering_ari.csv")

    # SVM metrics
    print("\nProcessing SVM accuracy...")
    df_accuracy = find_best_svm(results_dir, 'accuracy')
    df_accuracy.to_csv(best_dir / 'best_svm_accuracy.csv', index=False)
    print(f"  Saved {len(df_accuracy)} rows to best_svm_accuracy.csv")

    print("\nProcessing SVM F1...")
    df_f1 = find_best_svm(results_dir, 'f1')
    df_f1.to_csv(best_dir / 'best_svm_f1.csv', index=False)
    print(f"  Saved {len(df_f1)} rows to best_svm_f1.csv")

    print(f"\nAll best files saved to: {best_dir}")

    # Print full results
    print("\n" + "="*80)
    print("BEST CLUSTERING SILHOUETTE (6 methods × 4 datasets = 24 rows)")
    print("="*80)
    print(df_silhouette.to_string(index=False))

    print("\n" + "="*80)
    print("BEST CLUSTERING ARI (6 methods × 4 datasets = 24 rows)")
    print("="*80)
    print(df_ari.to_string(index=False))

    print("\n" + "="*80)
    print("BEST SVM ACCURACY (6 methods × 4 datasets = 24 rows)")
    print("="*80)
    print(df_accuracy.to_string(index=False))

    print("\n" + "="*80)
    print("BEST SVM F1 (6 methods × 4 datasets = 24 rows)")
    print("="*80)
    print(df_f1.to_string(index=False))


if __name__ == '__main__':
    main()
