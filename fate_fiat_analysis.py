"""
FATE and FIAT parameter sensitivity analysis.
Analyzes how clustering and SVM scores change with each parameter (vs, mc, neg).

Groups by each parameter to show its effect on performance:
- By vector size (64, 128, 256): averaged over mc and neg
- By min count (1, 2): averaged over vs and neg
- By negative samples (5, 10): averaged over vs and mc

Uses KMeans for clustering and linear kernel for SVM.

Output: Separate CSV for each grouping, with mean/median/std for each metric.
"""

import numpy as np
import pandas as pd
from pathlib import Path


METHODS = ['fate', 'fiat']
DATASETS = ['food', 'mushrooms', 'retail', 'snippets']

# Parameter values
VECTOR_SIZES = [64, 128, 256]
MIN_COUNTS = [1, 2]
NEGATIVES = [5, 10]

# Fixed algorithm/kernel
CLUSTERING_ALGORITHM = 'KMeans'
SVM_KERNEL = 'linear'


def get_filename(method, vs, mc, neg):
    """Generate filename for given method and parameters."""
    return f"{method}_vs{vs}_mc{mc}_neg{neg}.csv"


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


def collect_all_scores(method, dataset, clustering_dir, svm_dir):
    """Collect all scores for a method-dataset pair across all parameter combos."""
    scores = []

    for vs in VECTOR_SIZES:
        for mc in MIN_COUNTS:
            for neg in NEGATIVES:
                filename = get_filename(method, vs, mc, neg)

                df_clust = load_file(clustering_dir, filename)
                df_svm = load_file(svm_dir, filename)

                sil = get_score(df_clust, dataset, 'silhouette', 'algorithm', CLUSTERING_ALGORITHM) if not df_clust.empty else None
                ari = get_score(df_clust, dataset, 'ari', 'algorithm', CLUSTERING_ALGORITHM) if not df_clust.empty else None
                acc = get_score(df_svm, dataset, 'accuracy', 'kernel', SVM_KERNEL) if not df_svm.empty else None
                f1 = get_score(df_svm, dataset, 'f1', 'kernel', SVM_KERNEL) if not df_svm.empty else None

                scores.append({
                    'vs': vs,
                    'mc': mc,
                    'neg': neg,
                    'silhouette': sil,
                    'ari': ari,
                    'acc': acc,
                    'f1': f1,
                })

    return scores


def analyze_by_parameter(method, clustering_dir, svm_dir):
    """Analyze scores grouped by each parameter."""

    results_by_vs = []
    results_by_mc = []
    results_by_neg = []

    for dataset in DATASETS:
        scores = collect_all_scores(method, dataset, clustering_dir, svm_dir)

        # Group by vector size
        for vs in VECTOR_SIZES:
            subset = [s for s in scores if s['vs'] == vs]
            sil_mean, sil_median, sil_std = compute_stats([s['silhouette'] for s in subset])
            ari_mean, ari_median, ari_std = compute_stats([s['ari'] for s in subset])
            acc_mean, acc_median, acc_std = compute_stats([s['acc'] for s in subset])
            f1_mean, f1_median, f1_std = compute_stats([s['f1'] for s in subset])

            results_by_vs.append({
                'method': method,
                'dataset': dataset,
                'vs': vs,
                'silhouette_mean': sil_mean, 'silhouette_median': sil_median, 'silhouette_std': sil_std,
                'ari_mean': ari_mean, 'ari_median': ari_median, 'ari_std': ari_std,
                'acc_mean': acc_mean, 'acc_median': acc_median, 'acc_std': acc_std,
                'f1_mean': f1_mean, 'f1_median': f1_median, 'f1_std': f1_std,
            })

        # Group by min count
        for mc in MIN_COUNTS:
            subset = [s for s in scores if s['mc'] == mc]
            sil_mean, sil_median, sil_std = compute_stats([s['silhouette'] for s in subset])
            ari_mean, ari_median, ari_std = compute_stats([s['ari'] for s in subset])
            acc_mean, acc_median, acc_std = compute_stats([s['acc'] for s in subset])
            f1_mean, f1_median, f1_std = compute_stats([s['f1'] for s in subset])

            results_by_mc.append({
                'method': method,
                'dataset': dataset,
                'mc': mc,
                'silhouette_mean': sil_mean, 'silhouette_median': sil_median, 'silhouette_std': sil_std,
                'ari_mean': ari_mean, 'ari_median': ari_median, 'ari_std': ari_std,
                'acc_mean': acc_mean, 'acc_median': acc_median, 'acc_std': acc_std,
                'f1_mean': f1_mean, 'f1_median': f1_median, 'f1_std': f1_std,
            })

        # Group by negative samples
        for neg in NEGATIVES:
            subset = [s for s in scores if s['neg'] == neg]
            sil_mean, sil_median, sil_std = compute_stats([s['silhouette'] for s in subset])
            ari_mean, ari_median, ari_std = compute_stats([s['ari'] for s in subset])
            acc_mean, acc_median, acc_std = compute_stats([s['acc'] for s in subset])
            f1_mean, f1_median, f1_std = compute_stats([s['f1'] for s in subset])

            results_by_neg.append({
                'method': method,
                'dataset': dataset,
                'neg': neg,
                'silhouette_mean': sil_mean, 'silhouette_median': sil_median, 'silhouette_std': sil_std,
                'ari_mean': ari_mean, 'ari_median': ari_median, 'ari_std': ari_std,
                'acc_mean': acc_mean, 'acc_median': acc_median, 'acc_std': acc_std,
                'f1_mean': f1_mean, 'f1_median': f1_median, 'f1_std': f1_std,
            })

    return results_by_vs, results_by_mc, results_by_neg


def compute_deltas(df_by_vs, df_by_mc, df_by_neg):
    """Compute delta values for each parameter change."""
    metrics = ['silhouette_mean', 'ari_mean', 'acc_mean', 'f1_mean']
    delta_rows = []

    for method in METHODS:
        for dataset in DATASETS:
            row = {'method': method, 'dataset': dataset}

            # Delta for vs: 256 - 64
            vs_256 = df_by_vs[(df_by_vs['method'] == method) &
                              (df_by_vs['dataset'] == dataset) &
                              (df_by_vs['vs'] == 256)]
            vs_64 = df_by_vs[(df_by_vs['method'] == method) &
                             (df_by_vs['dataset'] == dataset) &
                             (df_by_vs['vs'] == 64)]

            for metric in metrics:
                short_name = metric.replace('_mean', '')
                if not vs_256.empty and not vs_64.empty:
                    val_256 = vs_256[metric].values[0]
                    val_64 = vs_64[metric].values[0]
                    if val_256 is not None and val_64 is not None:
                        row[f'delta_vs_{short_name}'] = val_256 - val_64
                    else:
                        row[f'delta_vs_{short_name}'] = None
                else:
                    row[f'delta_vs_{short_name}'] = None

            # Delta for mc: 2 - 1
            mc_2 = df_by_mc[(df_by_mc['method'] == method) &
                            (df_by_mc['dataset'] == dataset) &
                            (df_by_mc['mc'] == 2)]
            mc_1 = df_by_mc[(df_by_mc['method'] == method) &
                            (df_by_mc['dataset'] == dataset) &
                            (df_by_mc['mc'] == 1)]

            for metric in metrics:
                short_name = metric.replace('_mean', '')
                if not mc_2.empty and not mc_1.empty:
                    val_2 = mc_2[metric].values[0]
                    val_1 = mc_1[metric].values[0]
                    if val_2 is not None and val_1 is not None:
                        row[f'delta_mc_{short_name}'] = val_2 - val_1
                    else:
                        row[f'delta_mc_{short_name}'] = None
                else:
                    row[f'delta_mc_{short_name}'] = None

            # Delta for neg: 10 - 5
            neg_10 = df_by_neg[(df_by_neg['method'] == method) &
                               (df_by_neg['dataset'] == dataset) &
                               (df_by_neg['neg'] == 10)]
            neg_5 = df_by_neg[(df_by_neg['method'] == method) &
                              (df_by_neg['dataset'] == dataset) &
                              (df_by_neg['neg'] == 5)]

            for metric in metrics:
                short_name = metric.replace('_mean', '')
                if not neg_10.empty and not neg_5.empty:
                    val_10 = neg_10[metric].values[0]
                    val_5 = neg_5[metric].values[0]
                    if val_10 is not None and val_5 is not None:
                        row[f'delta_neg_{short_name}'] = val_10 - val_5
                    else:
                        row[f'delta_neg_{short_name}'] = None
                else:
                    row[f'delta_neg_{short_name}'] = None

            delta_rows.append(row)

    return pd.DataFrame(delta_rows)


def main():
    results_dir = Path('results/20251216_001649')
    clustering_dir = results_dir / 'clustering'
    svm_dir = results_dir / 'svm'

    best_dir = results_dir / 'best'
    best_dir.mkdir(exist_ok=True)

    all_by_vs = []
    all_by_mc = []
    all_by_neg = []

    for method in METHODS:
        print(f"Processing {method.upper()}...")
        by_vs, by_mc, by_neg = analyze_by_parameter(method, clustering_dir, svm_dir)
        all_by_vs.extend(by_vs)
        all_by_mc.extend(by_mc)
        all_by_neg.extend(by_neg)

    # Create DataFrames
    df_by_vs = pd.DataFrame(all_by_vs)
    df_by_mc = pd.DataFrame(all_by_mc)
    df_by_neg = pd.DataFrame(all_by_neg)

    # Compute deltas
    print("Computing deltas...")
    df_deltas = compute_deltas(df_by_vs, df_by_mc, df_by_neg)

    # Save CSVs
    df_by_vs.to_csv(best_dir / 'fate_fiat_by_vs.csv', index=False)
    df_by_mc.to_csv(best_dir / 'fate_fiat_by_mc.csv', index=False)
    df_by_neg.to_csv(best_dir / 'fate_fiat_by_neg.csv', index=False)
    df_deltas.to_csv(best_dir / 'fate_fiat_delta.csv', index=False)

    print(f"\nClustering: {CLUSTERING_ALGORITHM}, SVM: {SVM_KERNEL}")
    print(f"Saved to: {best_dir}")

    # Print summaries
    simple_cols_vs = ['method', 'dataset', 'vs', 'silhouette_mean', 'ari_mean', 'acc_mean', 'f1_mean']
    simple_cols_mc = ['method', 'dataset', 'mc', 'silhouette_mean', 'ari_mean', 'acc_mean', 'f1_mean']
    simple_cols_neg = ['method', 'dataset', 'neg', 'silhouette_mean', 'ari_mean', 'acc_mean', 'f1_mean']

    print("\n" + "="*100)
    print("BY VECTOR SIZE (vs)")
    print("="*100)
    print(df_by_vs[simple_cols_vs].to_string(index=False))

    print("\n" + "="*100)
    print("BY MIN COUNT (mc)")
    print("="*100)
    print(df_by_mc[simple_cols_mc].to_string(index=False))

    print("\n" + "="*100)
    print("BY NEGATIVE SAMPLES (neg)")
    print("="*100)
    print(df_by_neg[simple_cols_neg].to_string(index=False))

    print("\n" + "="*100)
    print("DELTA VALUES (vs: 256-64, mc: 2-1, neg: 10-5)")
    print("="*100)
    print(df_deltas.to_string(index=False))


if __name__ == '__main__':
    main()
