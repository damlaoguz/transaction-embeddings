"""
Extended Results Analysis

Generates aggregated analysis focusing on alignment between clustering quality
(silhouette) and label agreement (ARI). Key insight: we find configurations
where BOTH metrics are high using alignment score = (silhouette+1) × (ARI+1).

All metrics (silhouette, ARI, accuracy) are evaluated on the SAME embedding
configuration, ensuring fair comparison.

Usage:
    python analysis_extended.py --results results/20251216_001649

Outputs:
    analysis_extended/
        - practical_leaderboard.csv       (best config per method×dataset, all metrics on same embedding)
        - best_alignment_per_algorithm.csv (best alignment per method×dataset×algorithm)
        - best_alignment_summary.csv      (best alignment across algorithms per method×dataset)
        - cross_task_validation.csv       (SVM accuracy for best clustering configs)
        - hyperparameter_sensitivity.csv  (all configs for best algorithm, comparison to best)
"""

import os
import re
import argparse
import pandas as pd
import numpy as np
from glob import glob


# Constants
METHODS = ['word2vec', 'doc2vec_dm', 'doc2vec_dbow', 'fiat', 'mate', 'fate']
DATASETS = ['food', 'mushrooms', 'retail', 'snippets']
CLUSTERING_ALGORITHMS = ['KMeans', 'SphericalKMeans', 'DBSCAN', 'Agglomerative', 'GMM', 'GMM_PCA_Diag']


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
            # Parse MATE weights from filename if not in columns
            if 'mate' in os.path.basename(f) and 'w_dv' not in df.columns:
                weights = parse_mate_weights(os.path.basename(f))
                if weights:
                    df['w_dv'] = weights[0]
                    df['w_wv'] = weights[1]
                    df['w_meta'] = weights[2]
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(files)} files, {len(combined)} total rows for {result_type}")
    return combined


def parse_mate_weights(filename: str) -> tuple:
    """Parse MATE weights from filename like mate_vs64_mc1_neg5_w0.33_0.33_0.33.csv"""
    match = re.search(r'_w([\d.]+)_([\d.]+)_([\d.]+)', filename)
    if match:
        return (float(match.group(1)), float(match.group(2)), float(match.group(3)))
    return None


def get_hyperparam_str(row: pd.Series, include_weights: bool = True) -> str:
    """Create a string representation of hyperparameters."""
    vs_col = 'embedding_dim' if 'embedding_dim' in row.index else 'vector_size'
    vs = row.get(vs_col, '?')
    mc = row.get('min_count', '?')
    neg = row.get('negative', '?')

    params = f"vs={vs}, mc={mc}, neg={neg}"

    if include_weights and 'w_dv' in row.index and pd.notna(row.get('w_dv')):
        params += f", w={row['w_dv']:.2f}/{row['w_wv']:.2f}/{row['w_meta']:.2f}"

    return params


def create_practical_leaderboard(clust_df: pd.DataFrame, svm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create practical leaderboard: for each method × dataset, find the configuration
    that maximizes alignment score (sil+1)×(ARI+1), then report all metrics
    (silhouette, ARI, accuracy) for that SAME configuration.

    This ensures we're comparing apples to apples - all metrics on the same embedding.

    Column order: method, dataset, algorithm, vector_size, min_count, negative,
                  w_dv, w_wv, w_meta, silhouette, ari, alignment_score, accuracy, kernel
    """
    if clust_df.empty:
        return pd.DataFrame()

    # Add alignment score to clustering df
    clust_df = clust_df.copy()
    clust_df['alignment_score'] = clust_df.apply(
        lambda r: calculate_alignment_score(r['silhouette'], r['ari']), axis=1
    )

    results = []
    vs_col = 'vector_size'

    for method in METHODS:
        for dataset in DATASETS:
            # Find best alignment config for this method × dataset
            mask = (clust_df['method'] == method) & (clust_df['dataset'] == dataset)
            subset = clust_df[mask]

            if subset.empty:
                continue

            # Best alignment configuration
            best_idx = subset['alignment_score'].idxmax()
            best = subset.loc[best_idx]

            row = {
                'method': method,
                'dataset': dataset,
                'algorithm': best.get('algorithm', ''),
                'vector_size': best[vs_col],
                'min_count': best['min_count'],
                'negative': best['negative'],
                'w_dv': best.get('w_dv', np.nan),
                'w_wv': best.get('w_wv', np.nan),
                'w_meta': best.get('w_meta', np.nan),
                'silhouette': best['silhouette'],
                'ari': best['ari'],
                'alignment_score': best['alignment_score'],
            }

            # Look up SVM accuracy for the SAME hyperparameters
            if not svm_df.empty:
                vs_col_svm = 'embedding_dim' if 'embedding_dim' in svm_df.columns else 'vector_size'
                svm_mask = (
                    (svm_df['method'] == method) &
                    (svm_df['dataset'] == dataset) &
                    (svm_df[vs_col_svm] == best[vs_col]) &
                    (svm_df['min_count'] == best['min_count']) &
                    (svm_df['negative'] == best['negative'])
                )

                # For MATE, also match weights
                if method == 'mate' and pd.notna(best.get('w_dv')):
                    if 'w_dv' in svm_df.columns:
                        svm_mask = svm_mask & (
                            (abs(svm_df['w_dv'] - best['w_dv']) < 0.01) &
                            (abs(svm_df['w_wv'] - best['w_wv']) < 0.01) &
                            (abs(svm_df['w_meta'] - best['w_meta']) < 0.01)
                        )

                svm_subset = svm_df[svm_mask]

                if not svm_subset.empty:
                    # Get best accuracy across kernels
                    best_acc_idx = svm_subset['accuracy'].idxmax()
                    best_acc_row = svm_subset.loc[best_acc_idx]
                    row['accuracy'] = best_acc_row['accuracy']
                    row['kernel'] = best_acc_row['kernel']
                    row['f1'] = best_acc_row.get('f1', np.nan)
                else:
                    row['accuracy'] = np.nan
                    row['kernel'] = ''
                    row['f1'] = np.nan
            else:
                row['accuracy'] = np.nan
                row['kernel'] = ''
                row['f1'] = np.nan

            results.append(row)

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        col_order = ['method', 'dataset', 'algorithm', 'vector_size', 'min_count', 'negative',
                     'w_dv', 'w_wv', 'w_meta', 'silhouette', 'ari', 'alignment_score',
                     'accuracy', 'kernel', 'f1']
        col_order = [c for c in col_order if c in result_df.columns]
        result_df = result_df[col_order]

    return result_df


def calculate_alignment_score(silhouette: float, ari: float) -> float:
    """Calculate alignment score as (silhouette+1) × (ARI+1)."""
    return (silhouette + 1) * (ari + 1)


def best_alignment_per_algorithm(clust_df: pd.DataFrame) -> pd.DataFrame:
    """
    Find best alignment configuration for each method × dataset × algorithm.
    Alignment score = (silhouette+1) × (ARI+1)

    Column order: method, dataset, algorithm, vector_size, min_count, negative,
                  w_dv, w_wv, w_meta, silhouette, ari, alignment_score, other metrics
    """
    if clust_df.empty:
        return pd.DataFrame()

    # Add alignment score column
    clust_df = clust_df.copy()
    clust_df['alignment_score'] = clust_df.apply(
        lambda r: calculate_alignment_score(r['silhouette'], r['ari']), axis=1
    )

    results = []

    for method in METHODS:
        for dataset in DATASETS:
            for algo in CLUSTERING_ALGORITHMS:
                mask = (
                    (clust_df['method'] == method) &
                    (clust_df['dataset'] == dataset) &
                    (clust_df['algorithm'] == algo)
                )
                subset = clust_df[mask]

                if subset.empty:
                    continue

                # Find best alignment
                best_idx = subset['alignment_score'].idxmax()
                best = subset.loc[best_idx]

                vs_col = 'embedding_dim' if 'embedding_dim' in best.index else 'vector_size'

                # Consistent column order: method, dataset, algorithm, hyperparams, weights, metrics
                row = {
                    'method': method,
                    'dataset': dataset,
                    'algorithm': algo,
                    'vector_size': best[vs_col],
                    'min_count': best['min_count'],
                    'negative': best['negative'],
                    'w_dv': best.get('w_dv', np.nan),
                    'w_wv': best.get('w_wv', np.nan),
                    'w_meta': best.get('w_meta', np.nan),
                    'silhouette': best['silhouette'],
                    'ari': best['ari'],
                    'alignment_score': best['alignment_score'],
                }

                # Add other clustering metrics for reference
                for metric in ['v_measure', 'ami', 'homogeneity', 'completeness']:
                    if metric in best.index:
                        row[metric] = best[metric]

                results.append(row)

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        # Ensure column order
        col_order = ['method', 'dataset', 'algorithm', 'vector_size', 'min_count', 'negative',
                     'w_dv', 'w_wv', 'w_meta', 'silhouette', 'ari', 'alignment_score',
                     'v_measure', 'ami', 'homogeneity', 'completeness']
        col_order = [c for c in col_order if c in result_df.columns]
        result_df = result_df[col_order]
        result_df = result_df.sort_values(
            ['method', 'dataset', 'alignment_score'],
            ascending=[True, True, False]
        )

    return result_df


def best_alignment_summary(alignment_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize best alignment across all algorithms for each method × dataset.

    Column order: method, dataset, algorithm, vector_size, min_count, negative,
                  w_dv, w_wv, w_meta, silhouette, ari, alignment_score
    """
    if alignment_df.empty:
        return pd.DataFrame()

    results = []

    for method in METHODS:
        for dataset in DATASETS:
            mask = (alignment_df['method'] == method) & (alignment_df['dataset'] == dataset)
            subset = alignment_df[mask]

            if subset.empty:
                continue

            # Best overall
            best_idx = subset['alignment_score'].idxmax()
            best = subset.loc[best_idx]

            # Consistent column order
            row = {
                'method': method,
                'dataset': dataset,
                'algorithm': best['algorithm'],
                'vector_size': best['vector_size'],
                'min_count': best['min_count'],
                'negative': best['negative'],
                'w_dv': best.get('w_dv', np.nan),
                'w_wv': best.get('w_wv', np.nan),
                'w_meta': best.get('w_meta', np.nan),
                'silhouette': best['silhouette'],
                'ari': best['ari'],
                'alignment_score': best['alignment_score'],
            }

            results.append(row)

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        col_order = ['method', 'dataset', 'algorithm', 'vector_size', 'min_count', 'negative',
                     'w_dv', 'w_wv', 'w_meta', 'silhouette', 'ari', 'alignment_score']
        result_df = result_df[col_order]

    return result_df


def cross_task_validation(alignment_summary: pd.DataFrame, svm_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each best clustering configuration, look up the SVM accuracy
    with the same hyperparameters.

    Column order: method, dataset, algorithm, vector_size, min_count, negative,
                  w_dv, w_wv, w_meta, clustering metrics, classification metrics
    """
    if alignment_summary.empty or svm_df.empty:
        return pd.DataFrame()

    results = []

    for _, row in alignment_summary.iterrows():
        method = row['method']
        dataset = row['dataset']
        vs = row['vector_size']
        mc = row['min_count']
        neg = row['negative']

        # Build mask for SVM results
        vs_col = 'embedding_dim' if 'embedding_dim' in svm_df.columns else 'vector_size'

        mask = (
            (svm_df['method'] == method) &
            (svm_df['dataset'] == dataset) &
            (svm_df[vs_col] == vs) &
            (svm_df['min_count'] == mc) &
            (svm_df['negative'] == neg)
        )

        # For MATE, also match weights
        if method == 'mate' and 'w_dv' in row.index and pd.notna(row.get('w_dv')):
            if 'w_dv' in svm_df.columns:
                mask = mask & (
                    (abs(svm_df['w_dv'] - row['w_dv']) < 0.01) &
                    (abs(svm_df['w_wv'] - row['w_wv']) < 0.01) &
                    (abs(svm_df['w_meta'] - row['w_meta']) < 0.01)
                )

        subset = svm_df[mask]

        # Consistent column order
        result_row = {
            'method': method,
            'dataset': dataset,
            'clustering_algorithm': row['algorithm'],
            'vector_size': vs,
            'min_count': mc,
            'negative': neg,
            'w_dv': row.get('w_dv', np.nan),
            'w_wv': row.get('w_wv', np.nan),
            'w_meta': row.get('w_meta', np.nan),
            'silhouette': row['silhouette'],
            'ari': row['ari'],
            'alignment_score': row['alignment_score'],
        }

        if not subset.empty:
            # Get accuracy for each kernel
            for kernel in ['linear', 'rbf', 'poly']:
                kernel_subset = subset[subset['kernel'] == kernel]
                if not kernel_subset.empty:
                    result_row[f'accuracy_{kernel}'] = kernel_subset['accuracy'].values[0]
                    result_row[f'f1_{kernel}'] = kernel_subset['f1'].values[0]

            # Best accuracy across kernels
            best_acc_idx = subset['accuracy'].idxmax()
            best_acc_row = subset.loc[best_acc_idx]
            result_row['best_accuracy'] = best_acc_row['accuracy']
            result_row['best_kernel'] = best_acc_row['kernel']
        else:
            result_row['accuracy_linear'] = np.nan
            result_row['accuracy_rbf'] = np.nan
            result_row['accuracy_poly'] = np.nan
            result_row['f1_linear'] = np.nan
            result_row['f1_rbf'] = np.nan
            result_row['f1_poly'] = np.nan
            result_row['best_accuracy'] = np.nan
            result_row['best_kernel'] = ''

        results.append(result_row)

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        col_order = ['method', 'dataset', 'clustering_algorithm', 'vector_size', 'min_count', 'negative',
                     'w_dv', 'w_wv', 'w_meta', 'silhouette', 'ari', 'alignment_score',
                     'accuracy_linear', 'accuracy_rbf', 'accuracy_poly',
                     'f1_linear', 'f1_rbf', 'f1_poly', 'best_accuracy', 'best_kernel']
        col_order = [c for c in col_order if c in result_df.columns]
        result_df = result_df[col_order]

    return result_df


def hyperparameter_sensitivity(alignment_summary: pd.DataFrame, clust_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each best configuration, analyze how performance changes with
    nearby hyperparameter values.

    Column order: method, dataset, algorithm, vector_size, min_count, negative,
                  w_dv, w_wv, w_meta, silhouette, ari, alignment_score, comparison cols
    """
    if alignment_summary.empty or clust_df.empty:
        return pd.DataFrame()

    # Add alignment score to clustering df
    clust_df = clust_df.copy()
    clust_df['alignment_score'] = clust_df.apply(
        lambda r: calculate_alignment_score(r['silhouette'], r['ari']), axis=1
    )

    results = []
    vs_col = 'embedding_dim' if 'embedding_dim' in clust_df.columns else 'vector_size'

    for _, best_row in alignment_summary.iterrows():
        method = best_row['method']
        dataset = best_row['dataset']
        best_algo = best_row['algorithm']
        best_vs = best_row['vector_size']
        best_mc = best_row['min_count']
        best_neg = best_row['negative']
        best_w_dv = best_row.get('w_dv', np.nan)
        best_w_wv = best_row.get('w_wv', np.nan)
        best_w_meta = best_row.get('w_meta', np.nan)

        # Get all configs for this method × dataset × algorithm
        mask = (
            (clust_df['method'] == method) &
            (clust_df['dataset'] == dataset) &
            (clust_df['algorithm'] == best_algo)
        )
        subset = clust_df[mask]

        if subset.empty:
            continue

        # For each config, calculate how it compares to best
        for _, config_row in subset.iterrows():
            config_w_dv = config_row.get('w_dv', np.nan)
            config_w_wv = config_row.get('w_wv', np.nan)
            config_w_meta = config_row.get('w_meta', np.nan)

            # Check if this is the best config
            is_best = (
                config_row[vs_col] == best_vs and
                config_row['min_count'] == best_mc and
                config_row['negative'] == best_neg
            )

            # For MATE, also check weights match
            if method == 'mate' and pd.notna(config_w_dv) and pd.notna(best_w_dv):
                is_best = is_best and (
                    abs(config_w_dv - best_w_dv) < 0.01 and
                    abs(config_w_wv - best_w_wv) < 0.01 and
                    abs(config_w_meta - best_w_meta) < 0.01
                )

            # Consistent column order
            row = {
                'method': method,
                'dataset': dataset,
                'algorithm': best_algo,
                'vector_size': config_row[vs_col],
                'min_count': config_row['min_count'],
                'negative': config_row['negative'],
                'w_dv': config_w_dv,
                'w_wv': config_w_wv,
                'w_meta': config_w_meta,
                'silhouette': config_row['silhouette'],
                'ari': config_row['ari'],
                'alignment_score': config_row['alignment_score'],
                'is_best': is_best,
                'vs_diff': config_row[vs_col] - best_vs,
                'mc_diff': config_row['min_count'] - best_mc,
                'neg_diff': config_row['negative'] - best_neg,
                'alignment_diff': config_row['alignment_score'] - best_row['alignment_score'],
            }

            results.append(row)

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        col_order = ['method', 'dataset', 'algorithm', 'vector_size', 'min_count', 'negative',
                     'w_dv', 'w_wv', 'w_meta', 'silhouette', 'ari', 'alignment_score',
                     'is_best', 'vs_diff', 'mc_diff', 'neg_diff', 'alignment_diff']
        result_df = result_df[col_order]
        result_df = result_df.sort_values(
            ['method', 'dataset', 'alignment_score'],
            ascending=[True, True, False]
        )

    return result_df


def analyze_results(results_dir: str, output_dir: str):
    """Main analysis function."""

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    clust_df = load_all_results(results_dir, 'clustering')
    svm_df = load_all_results(results_dir, 'svm')

    if clust_df.empty and svm_df.empty:
        print("No data found. Exiting.")
        return

    # =========================================================================
    # 1. PRACTICAL LEADERBOARD (Best alignment config with all metrics)
    # =========================================================================
    print("\n" + "=" * 60)
    print("1. PRACTICAL LEADERBOARD")
    print("=" * 60)
    print("Best configuration per method x dataset based on alignment score.")
    print("All metrics (silhouette, ARI, accuracy) are from the SAME embedding.\n")

    leaderboard = create_practical_leaderboard(clust_df, svm_df)
    leaderboard.to_csv(os.path.join(output_dir, 'practical_leaderboard.csv'), index=False)
    print(f"Saved: practical_leaderboard.csv ({len(leaderboard)} rows)")

    # Print full leaderboard
    print("\n" + leaderboard.to_string(index=False, float_format='%.4f'))

    # =========================================================================
    # 2. BEST ALIGNMENT PER ALGORITHM
    # =========================================================================
    print("\n" + "=" * 60)
    print("2. BEST ALIGNMENT PER ALGORITHM")
    print("=" * 60)

    alignment_per_algo = best_alignment_per_algorithm(clust_df)
    if not alignment_per_algo.empty:
        alignment_per_algo.to_csv(
            os.path.join(output_dir, 'best_alignment_per_algorithm.csv'),
            index=False
        )
        print(f"Saved: best_alignment_per_algorithm.csv ({len(alignment_per_algo)} rows)")

        print("\nBest alignment per method x dataset x algorithm:")
        display_cols = ['method', 'dataset', 'algorithm', 'vector_size', 'min_count', 'negative',
                        'w_dv', 'w_wv', 'w_meta', 'silhouette', 'ari', 'alignment_score']
        print(alignment_per_algo[display_cols].to_string(index=False, float_format='%.4f'))

    # =========================================================================
    # 3. BEST ALIGNMENT SUMMARY
    # =========================================================================
    print("\n" + "=" * 60)
    print("3. BEST ALIGNMENT SUMMARY")
    print("=" * 60)

    alignment_summary = best_alignment_summary(alignment_per_algo)
    if not alignment_summary.empty:
        alignment_summary.to_csv(
            os.path.join(output_dir, 'best_alignment_summary.csv'),
            index=False
        )
        print(f"Saved: best_alignment_summary.csv ({len(alignment_summary)} rows)")

        print("\nBest alignment (across algorithms) per method x dataset:")
        # Print all columns
        print(alignment_summary.to_string(index=False, float_format='%.4f'))

    # =========================================================================
    # 4. CROSS-TASK VALIDATION
    # =========================================================================
    print("\n" + "=" * 60)
    print("4. CROSS-TASK VALIDATION")
    print("=" * 60)

    cross_validation = cross_task_validation(alignment_summary, svm_df)
    if not cross_validation.empty:
        cross_validation.to_csv(
            os.path.join(output_dir, 'cross_task_validation.csv'),
            index=False
        )
        print(f"Saved: cross_task_validation.csv ({len(cross_validation)} rows)")

        print("\nSVM accuracy for best clustering configs:")
        # Print all columns
        print(cross_validation.to_string(index=False, float_format='%.4f'))

    # =========================================================================
    # 5. HYPERPARAMETER SENSITIVITY
    # =========================================================================
    print("\n" + "=" * 60)
    print("5. HYPERPARAMETER SENSITIVITY")
    print("=" * 60)

    sensitivity = hyperparameter_sensitivity(alignment_summary, clust_df)
    if not sensitivity.empty:
        sensitivity.to_csv(
            os.path.join(output_dir, 'hyperparameter_sensitivity.csv'),
            index=False
        )
        print(f"Saved: hyperparameter_sensitivity.csv ({len(sensitivity)} rows)")

        # Show only best configs for summary (is_best=True)
        best_only = sensitivity[sensitivity['is_best'] == True]
        if not best_only.empty:
            print("\nBest configurations (is_best=True):")
            print(best_only.to_string(index=False, float_format='%.4f'))

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {output_dir}/")
    print("\nFiles generated:")
    print("  - practical_leaderboard.csv       (best config per method x dataset, all metrics on same embedding)")
    print("  - best_alignment_per_algorithm.csv (best alignment per method x dataset x algorithm)")
    print("  - best_alignment_summary.csv      (best alignment across algorithms)")
    print("  - cross_task_validation.csv       (SVM accuracy for best clustering configs)")
    print("  - hyperparameter_sensitivity.csv  (all configs for best algorithm, comparison to best)")


def main():
    parser = argparse.ArgumentParser(description='Extended results analysis')
    parser.add_argument('--results', type=str, required=True,
                        help='Path to results directory (e.g., results/20251216_001649)')
    parser.add_argument('--output', type=str, default='analysis_extended',
                        help='Output directory (default: analysis_extended)')
    args = parser.parse_args()

    if not os.path.exists(args.results):
        print(f"Error: Results directory not found: {args.results}")
        return

    analyze_results(args.results, args.output)


if __name__ == '__main__':
    main()
