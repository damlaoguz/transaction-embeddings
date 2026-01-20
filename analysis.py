"""
Phase 4: Results Analysis

Aggregates evaluation results to find best configurations and generate
summary statistics for the paper.

Usage:
    python analysis.py --results results/20251216_001649

Outputs:
    analysis/clustering/
        - best_per_method_dataset.csv   (best config for each method+dataset)
        - best_per_method.csv           (best method averaged across datasets)
        - best_per_dataset.csv          (best method for each dataset)
        - hyperparameter_impact.csv     (effect of vs/mc/neg on results)
        - mate_weight_analysis.csv      (MATE weight configurations)
        - summary_statistics.csv        (mean/std/min/max per method)
    analysis/svm/
        - same structure as clustering
        - kernel_analysis.csv           (comparison of kernels)
"""

import os
import argparse
import pandas as pd
import numpy as np
from glob import glob

# Metrics to analyze
CLUSTERING_METRICS = ['ari', 'v_measure', 'silhouette', 'ami', 'homogeneity', 'completeness']
SVM_METRICS = ['accuracy', 'f1', 'precision', 'recall']


def load_all_results(results_dir: str, result_type: str) -> pd.DataFrame:
    """Load all CSV files from clustering or svm directory into one DataFrame."""
    pattern = os.path.join(results_dir, result_type, '*.csv')
    files = glob(pattern)

    if not files:
        print(f"No files found matching {pattern}")
        return pd.DataFrame()

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(files)} files, {len(combined)} total rows for {result_type}")
    return combined


def get_config_cols(df: pd.DataFrame) -> list:
    """Get configuration columns present in the dataframe."""
    possible = ['method', 'vector_size', 'embedding_dim', 'min_count', 'negative', 'dataset']
    return [c for c in possible if c in df.columns]


def best_per_method_dataset(df: pd.DataFrame, metrics: list, result_type: str) -> pd.DataFrame:
    """Find best configuration for each method+dataset combination."""
    results = []

    # Use vector_size or embedding_dim depending on result type
    vs_col = 'embedding_dim' if 'embedding_dim' in df.columns else 'vector_size'

    for (method, dataset), group in df.groupby(['method', 'dataset']):
        row = {'method': method, 'dataset': dataset}

        for metric in metrics:
            if metric not in group.columns:
                continue

            # Find best row for this metric
            if metric == 'davies_bouldin':  # Lower is better
                best_idx = group[metric].idxmin()
            else:  # Higher is better
                best_idx = group[metric].idxmax()

            best_row = group.loc[best_idx]
            row[f'best_{metric}'] = best_row[metric]
            row[f'{metric}_vs'] = best_row[vs_col]
            row[f'{metric}_mc'] = best_row['min_count']
            row[f'{metric}_neg'] = best_row['negative']

            # Add algorithm for clustering
            if 'algorithm' in best_row:
                row[f'{metric}_algo'] = best_row['algorithm']
            # Add kernel for SVM
            if 'kernel' in best_row:
                row[f'{metric}_kernel'] = best_row['kernel']
            # Add MATE weights if present
            if 'w_dv' in best_row and pd.notna(best_row.get('w_dv')):
                row[f'{metric}_weights'] = f"{best_row['w_dv']:.2f}/{best_row['w_wv']:.2f}/{best_row['w_meta']:.2f}"

        results.append(row)

    return pd.DataFrame(results)


def best_per_method(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Find best method averaged across all datasets."""
    results = []

    for method, group in df.groupby('method'):
        row = {'method': method, 'n_configs': len(group)}

        for metric in metrics:
            if metric not in group.columns:
                continue

            row[f'{metric}_mean'] = group[metric].mean()
            row[f'{metric}_std'] = group[metric].std()
            row[f'{metric}_max'] = group[metric].max()
            row[f'{metric}_min'] = group[metric].min()

        results.append(row)

    result_df = pd.DataFrame(results)
    # Sort by first metric's mean (descending)
    if f'{metrics[0]}_mean' in result_df.columns:
        result_df = result_df.sort_values(f'{metrics[0]}_mean', ascending=False)

    return result_df


def best_per_dataset(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Find best method for each dataset (using max of best configs)."""
    results = []

    for dataset, ds_group in df.groupby('dataset'):
        row = {'dataset': dataset}

        for metric in metrics:
            if metric not in ds_group.columns:
                continue

            # Group by method and get max for each
            method_best = ds_group.groupby('method')[metric].max()

            # Find winning method
            if metric == 'davies_bouldin':
                winner = method_best.idxmin()
                row[f'{metric}_best_method'] = winner
                row[f'{metric}_best_score'] = method_best.min()
            else:
                winner = method_best.idxmax()
                row[f'{metric}_best_method'] = winner
                row[f'{metric}_best_score'] = method_best.max()

            # Add all method scores for comparison
            for method, score in method_best.items():
                row[f'{metric}_{method}'] = score

        results.append(row)

    return pd.DataFrame(results)


def hyperparameter_impact(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Analyze impact of hyperparameters on results."""
    results = []

    vs_col = 'embedding_dim' if 'embedding_dim' in df.columns else 'vector_size'

    # Analyze each hyperparameter
    for param in [vs_col, 'min_count', 'negative']:
        if param not in df.columns:
            continue

        for value, group in df.groupby(param):
            row = {'parameter': param, 'value': value, 'n_samples': len(group)}

            for metric in metrics:
                if metric not in group.columns:
                    continue
                row[f'{metric}_mean'] = group[metric].mean()
                row[f'{metric}_std'] = group[metric].std()

            results.append(row)

    return pd.DataFrame(results)


def mate_weight_analysis(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Analyze MATE weight configurations."""
    # Filter to MATE only
    mate_df = df[df['method'] == 'mate'].copy()

    if mate_df.empty or 'w_dv' not in mate_df.columns:
        return pd.DataFrame()

    results = []

    # Group by weight configuration
    for (w_dv, w_wv, w_meta), group in mate_df.groupby(['w_dv', 'w_wv', 'w_meta']):
        row = {
            'w_dv': w_dv,
            'w_wv': w_wv,
            'w_meta': w_meta,
            'weight_config': f"{w_dv:.2f}/{w_wv:.2f}/{w_meta:.2f}",
            'n_samples': len(group)
        }

        for metric in metrics:
            if metric not in group.columns:
                continue
            row[f'{metric}_mean'] = group[metric].mean()
            row[f'{metric}_std'] = group[metric].std()
            row[f'{metric}_max'] = group[metric].max()

        results.append(row)

    result_df = pd.DataFrame(results)
    if f'{metrics[0]}_mean' in result_df.columns:
        result_df = result_df.sort_values(f'{metrics[0]}_mean', ascending=False)

    return result_df


def summary_statistics(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Generate comprehensive summary statistics per method."""
    results = []

    for method, group in df.groupby('method'):
        row = {'method': method, 'n_total': len(group)}

        # Count by dataset
        row['n_datasets'] = group['dataset'].nunique()

        for metric in metrics:
            if metric not in group.columns:
                continue

            values = group[metric].dropna()
            row[f'{metric}_mean'] = values.mean()
            row[f'{metric}_std'] = values.std()
            row[f'{metric}_min'] = values.min()
            row[f'{metric}_max'] = values.max()
            row[f'{metric}_median'] = values.median()
            row[f'{metric}_q25'] = values.quantile(0.25)
            row[f'{metric}_q75'] = values.quantile(0.75)

        results.append(row)

    return pd.DataFrame(results)


def kernel_analysis(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Analyze SVM kernel performance."""
    if 'kernel' not in df.columns:
        return pd.DataFrame()

    results = []

    for kernel, group in df.groupby('kernel'):
        row = {'kernel': kernel, 'n_samples': len(group)}

        for metric in metrics:
            if metric not in group.columns:
                continue
            row[f'{metric}_mean'] = group[metric].mean()
            row[f'{metric}_std'] = group[metric].std()
            row[f'{metric}_max'] = group[metric].max()

        results.append(row)

    result_df = pd.DataFrame(results)
    if f'{metrics[0]}_mean' in result_df.columns:
        result_df = result_df.sort_values(f'{metrics[0]}_mean', ascending=False)

    return result_df


def algorithm_analysis(df: pd.DataFrame, metrics: list) -> pd.DataFrame:
    """Analyze clustering algorithm performance."""
    if 'algorithm' not in df.columns:
        return pd.DataFrame()

    results = []

    for algo, group in df.groupby('algorithm'):
        row = {'algorithm': algo, 'n_samples': len(group)}

        for metric in metrics:
            if metric not in group.columns:
                continue
            row[f'{metric}_mean'] = group[metric].mean()
            row[f'{metric}_std'] = group[metric].std()
            row[f'{metric}_max'] = group[metric].max()

        results.append(row)

    result_df = pd.DataFrame(results)
    if f'{metrics[0]}_mean' in result_df.columns:
        result_df = result_df.sort_values(f'{metrics[0]}_mean', ascending=False)

    return result_df


def create_leaderboard(clust_df: pd.DataFrame, svm_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a leaderboard showing best ARI (clustering) and Accuracy (SVM)
    for each method on each dataset, along with hyperparameters.

    Returns:
        - scores_df: DataFrame with best scores
        - params_df: DataFrame with hyperparameters for best scores
    """
    methods = ['word2vec', 'doc2vec_dm', 'doc2vec_dbow', 'fiat', 'mate', 'fate']
    datasets = ['food', 'mushrooms', 'retail', 'snippets']

    score_results = []
    param_results = []

    for method in methods:
        score_row = {'method': method}
        param_row = {'method': method}

        for dataset in datasets:
            # Best ARI for this method+dataset
            if not clust_df.empty:
                mask = (clust_df['method'] == method) & (clust_df['dataset'] == dataset)
                subset = clust_df[mask]
                if not subset.empty and 'ari' in subset.columns:
                    best_idx = subset['ari'].idxmax()
                    best_row = subset.loc[best_idx]
                    score_row[f'{dataset}_ari'] = best_row['ari']
                    # Get hyperparameters
                    vs = best_row.get('vector_size', best_row.get('embedding_dim', '?'))
                    mc = best_row.get('min_count', '?')
                    neg = best_row.get('negative', '?')
                    algo = best_row.get('algorithm', '')
                    param_row[f'{dataset}_ari_params'] = f"vs={vs},mc={mc},neg={neg}"
                    if algo:
                        param_row[f'{dataset}_ari_algo'] = algo
                    # Add MATE weights if present
                    if method == 'mate' and 'w_dv' in best_row and pd.notna(best_row.get('w_dv')):
                        param_row[f'{dataset}_ari_weights'] = f"{best_row['w_dv']:.2f}/{best_row['w_wv']:.2f}/{best_row['w_meta']:.2f}"
                else:
                    score_row[f'{dataset}_ari'] = np.nan
                    param_row[f'{dataset}_ari_params'] = ''
            else:
                score_row[f'{dataset}_ari'] = np.nan
                param_row[f'{dataset}_ari_params'] = ''

            # Best Accuracy for this method+dataset
            if not svm_df.empty:
                mask = (svm_df['method'] == method) & (svm_df['dataset'] == dataset)
                subset = svm_df[mask]
                if not subset.empty and 'accuracy' in subset.columns:
                    best_idx = subset['accuracy'].idxmax()
                    best_row = subset.loc[best_idx]
                    score_row[f'{dataset}_acc'] = best_row['accuracy']
                    # Get hyperparameters
                    vs = best_row.get('embedding_dim', best_row.get('vector_size', '?'))
                    mc = best_row.get('min_count', '?')
                    neg = best_row.get('negative', '?')
                    kernel = best_row.get('kernel', '')
                    param_row[f'{dataset}_acc_params'] = f"vs={vs},mc={mc},neg={neg}"
                    if kernel:
                        param_row[f'{dataset}_acc_kernel'] = kernel
                    # Add MATE weights if present
                    if method == 'mate' and 'w_dv' in best_row and pd.notna(best_row.get('w_dv')):
                        param_row[f'{dataset}_acc_weights'] = f"{best_row['w_dv']:.2f}/{best_row['w_wv']:.2f}/{best_row['w_meta']:.2f}"
                else:
                    score_row[f'{dataset}_acc'] = np.nan
                    param_row[f'{dataset}_acc_params'] = ''
            else:
                score_row[f'{dataset}_acc'] = np.nan
                param_row[f'{dataset}_acc_params'] = ''

        # Calculate average across datasets
        ari_cols = [f'{d}_ari' for d in datasets]
        acc_cols = [f'{d}_acc' for d in datasets]
        score_row['avg_ari'] = np.nanmean([score_row[c] for c in ari_cols])
        score_row['avg_acc'] = np.nanmean([score_row[c] for c in acc_cols])

        score_results.append(score_row)
        param_results.append(param_row)

    scores_df = pd.DataFrame(score_results)
    params_df = pd.DataFrame(param_results)

    # Reorder columns for scores
    col_order = ['method']
    for dataset in datasets:
        col_order.extend([f'{dataset}_ari', f'{dataset}_acc'])
    col_order.extend(['avg_ari', 'avg_acc'])
    scores_df = scores_df[col_order]

    return scores_df, params_df


def analyze_results(results_dir: str, output_dir: str):
    """Main analysis function."""

    # Create output directories
    clust_out = os.path.join(output_dir, 'clustering')
    svm_out = os.path.join(output_dir, 'svm')
    os.makedirs(clust_out, exist_ok=True)
    os.makedirs(svm_out, exist_ok=True)

    # =========================================================================
    # CLUSTERING ANALYSIS
    # =========================================================================
    print("\n" + "="*60)
    print("CLUSTERING ANALYSIS")
    print("="*60)

    clust_df = load_all_results(results_dir, 'clustering')

    if not clust_df.empty:
        # Best per method+dataset
        df = best_per_method_dataset(clust_df, CLUSTERING_METRICS, 'clustering')
        df.to_csv(os.path.join(clust_out, 'best_per_method_dataset.csv'), index=False)
        print(f"Saved: best_per_method_dataset.csv ({len(df)} rows)")

        # Best per method
        df = best_per_method(clust_df, CLUSTERING_METRICS)
        df.to_csv(os.path.join(clust_out, 'best_per_method.csv'), index=False)
        print(f"Saved: best_per_method.csv ({len(df)} rows)")

        # Best per dataset
        df = best_per_dataset(clust_df, CLUSTERING_METRICS)
        df.to_csv(os.path.join(clust_out, 'best_per_dataset.csv'), index=False)
        print(f"Saved: best_per_dataset.csv ({len(df)} rows)")

        # Hyperparameter impact
        df = hyperparameter_impact(clust_df, CLUSTERING_METRICS)
        df.to_csv(os.path.join(clust_out, 'hyperparameter_impact.csv'), index=False)
        print(f"Saved: hyperparameter_impact.csv ({len(df)} rows)")

        # MATE weight analysis
        df = mate_weight_analysis(clust_df, CLUSTERING_METRICS)
        if not df.empty:
            df.to_csv(os.path.join(clust_out, 'mate_weight_analysis.csv'), index=False)
            print(f"Saved: mate_weight_analysis.csv ({len(df)} rows)")

        # Summary statistics
        df = summary_statistics(clust_df, CLUSTERING_METRICS)
        df.to_csv(os.path.join(clust_out, 'summary_statistics.csv'), index=False)
        print(f"Saved: summary_statistics.csv ({len(df)} rows)")

        # Algorithm analysis
        df = algorithm_analysis(clust_df, CLUSTERING_METRICS)
        if not df.empty:
            df.to_csv(os.path.join(clust_out, 'algorithm_analysis.csv'), index=False)
            print(f"Saved: algorithm_analysis.csv ({len(df)} rows)")

    # =========================================================================
    # SVM ANALYSIS
    # =========================================================================
    print("\n" + "="*60)
    print("SVM ANALYSIS")
    print("="*60)

    svm_df = load_all_results(results_dir, 'svm')

    if not svm_df.empty:
        # Best per method+dataset
        df = best_per_method_dataset(svm_df, SVM_METRICS, 'svm')
        df.to_csv(os.path.join(svm_out, 'best_per_method_dataset.csv'), index=False)
        print(f"Saved: best_per_method_dataset.csv ({len(df)} rows)")

        # Best per method
        df = best_per_method(svm_df, SVM_METRICS)
        df.to_csv(os.path.join(svm_out, 'best_per_method.csv'), index=False)
        print(f"Saved: best_per_method.csv ({len(df)} rows)")

        # Best per dataset
        df = best_per_dataset(svm_df, SVM_METRICS)
        df.to_csv(os.path.join(svm_out, 'best_per_dataset.csv'), index=False)
        print(f"Saved: best_per_dataset.csv ({len(df)} rows)")

        # Hyperparameter impact
        df = hyperparameter_impact(svm_df, SVM_METRICS)
        df.to_csv(os.path.join(svm_out, 'hyperparameter_impact.csv'), index=False)
        print(f"Saved: hyperparameter_impact.csv ({len(df)} rows)")

        # MATE weight analysis
        df = mate_weight_analysis(svm_df, SVM_METRICS)
        if not df.empty:
            df.to_csv(os.path.join(svm_out, 'mate_weight_analysis.csv'), index=False)
            print(f"Saved: mate_weight_analysis.csv ({len(df)} rows)")

        # Summary statistics
        df = summary_statistics(svm_df, SVM_METRICS)
        df.to_csv(os.path.join(svm_out, 'summary_statistics.csv'), index=False)
        print(f"Saved: summary_statistics.csv ({len(df)} rows)")

        # Kernel analysis
        df = kernel_analysis(svm_df, SVM_METRICS)
        if not df.empty:
            df.to_csv(os.path.join(svm_out, 'kernel_analysis.csv'), index=False)
            print(f"Saved: kernel_analysis.csv ({len(df)} rows)")

    # =========================================================================
    # LEADERBOARD
    # =========================================================================
    print("\n" + "="*60)
    print("LEADERBOARD")
    print("="*60)

    leaderboard_scores, leaderboard_params = create_leaderboard(clust_df, svm_df)

    leaderboard_scores.to_csv(os.path.join(output_dir, 'leaderboard_scores.csv'), index=False)
    print(f"Saved: leaderboard_scores.csv ({len(leaderboard_scores)} rows)")

    leaderboard_params.to_csv(os.path.join(output_dir, 'leaderboard_params.csv'), index=False)
    print(f"Saved: leaderboard_params.csv ({len(leaderboard_params)} rows)")

    # Print leaderboard to console
    print("\nBest ARI (Clustering) and Accuracy (SVM) per method/dataset:\n")
    print(leaderboard_scores.to_string(index=False, float_format='%.4f'))

    print("\nHyperparameters for best results:\n")
    print(leaderboard_params.to_string(index=False))

    print("\n" + "="*60)
    print(f"Analysis complete! Results saved to: {output_dir}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Analyze evaluation results')
    parser.add_argument('--results', type=str, required=True,
                        help='Path to results directory (e.g., results/20251216_001649)')
    parser.add_argument('--output', type=str, default='analysis',
                        help='Output directory for analysis (default: analysis)')
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"Error: Results directory not found: {args.results}")
        return

    analyze_results(args.results, args.output)


if __name__ == '__main__':
    main()
