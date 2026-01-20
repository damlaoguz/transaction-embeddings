"""
Phase 1: Preprocessing - Elbow Detection and Frequent Itemset Generation

This script determines optimal min_support thresholds using the elbow method
from Trans2Vec (Nguyen et al., PAKDD 2018), then generates frequent itemsets.

The elbow method finds the point of maximum curvature in the support vs.
itemset count curve - where itemsets transition from slow to rapid growth.
This is computed as the point with maximum perpendicular distance from a
line connecting the first and last points of the normalized curve.

Reference: Rousseau et al. "Text categorization as a graph classification
problem" (ACL 2015)

Usage:
    python preprocessing.py [--dataset DATASET]

    If no dataset specified, processes all datasets.
"""

import os
import argparse
import numpy as np
from efficient_apriori import apriori

# Dataset-specific support ranges
# Mushrooms is dense, needs higher support values
SUPPORT_RANGES = {
    'food': {'start': 0.02, 'end': 0.001, 'step': 0.002},
    'mushrooms': {'start': 0.4, 'end': 0.1, 'step': 0.02},
    'retail': {'start': 0.02, 'end': 0.004, 'step': 0.002},
    'snippets': {'start': 0.02, 'end': 0.001, 'step': 0.002},
}

DATASETS_DIR = 'datasets'


def load_transactions(dataset_name: str) -> list[tuple]:
    """Load transactions from TR_{dataset}.txt file."""
    filepath = os.path.join(DATASETS_DIR, dataset_name, f'TR_{dataset_name}.txt')
    transactions = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            items = tuple(line.strip().split())
            if items:
                transactions.append(items)
    return transactions


def find_elbow(supports: list[float], counts: list[int]) -> int:
    """
    Find elbow point using perpendicular distance method (Trans2Vec/Rousseau et al.)

    The elbow is the point with maximum perpendicular distance from a line
    connecting the first and last points of the normalized curve.

    Returns the index of the elbow point.
    """
    n = len(supports)
    if n < 3:
        return 0

    # Normalize to [0, 1] range
    x = np.array(supports)
    y = np.array(counts, dtype=float)

    x_norm = (x - x.min()) / (x.max() - x.min()) if x.max() != x.min() else x
    y_norm = (y - y.min()) / (y.max() - y.min()) if y.max() != y.min() else y

    # Line from first point to last point
    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])

    # Calculate perpendicular distance for each point
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)

    if line_len == 0:
        return 0

    line_unit = line_vec / line_len

    max_dist = 0
    elbow_idx = 0

    for i in range(n):
        point = np.array([x_norm[i], y_norm[i]])
        point_vec = point - p1
        # Perpendicular distance = |cross product| / |line|
        dist = abs(np.cross(line_unit, point_vec))

        if dist > max_dist:
            max_dist = dist
            elbow_idx = i

    return elbow_idx


def detect_elbow(transactions: list[tuple], dataset_name: str,
                 max_itemsets: int = 50000) -> float:
    """
    Iterate through support values and detect elbow point using
    the perpendicular distance method from Trans2Vec.

    Stops early if itemset count exceeds max_itemsets to avoid memory issues.
    """
    config = SUPPORT_RANGES.get(dataset_name, SUPPORT_RANGES['food'])

    # Generate support values (descending)
    all_supports = []
    current = config['start']
    while current >= config['end']:
        all_supports.append(current)
        current -= config['step']
        current = round(current, 6)  # Avoid floating point issues

    print(f"  Testing up to {len(all_supports)} support values: {all_supports[0]:.4f} -> {all_supports[-1]:.4f}")

    supports = []
    counts = []

    for sup in all_supports:
        try:
            itemsets, _ = apriori(transactions, min_support=sup, max_length=10)
            count = sum(len(v) for v in itemsets.values()) if itemsets else 0
            supports.append(sup)
            counts.append(count)
            print(f"    support={sup:.4f}: {count} itemsets")

            # Safety stop if itemsets explode
            if count > max_itemsets:
                print(f"    -> Stopping early: itemset count exceeds {max_itemsets}")
                break

        except Exception as e:
            print(f"    support={sup:.4f}: Error - {e}")
            break

    if len(supports) < 3:
        print(f"    -> Not enough data points, using first support value")
        return supports[0] if supports else config['start']

    # Find elbow using perpendicular distance method
    elbow_idx = find_elbow(supports, counts)
    elbow_support = supports[elbow_idx]
    elbow_count = counts[elbow_idx]

    print(f"    -> Elbow found at index {elbow_idx}: support={elbow_support:.4f} ({elbow_count} itemsets)")

    return elbow_support


def generate_itemsets(transactions: list[tuple], min_support: float) -> list[tuple]:
    """Generate frequent itemsets at the given support level."""
    itemsets, _ = apriori(transactions, min_support=min_support, max_length=10)

    # Flatten all itemsets into a list
    all_itemsets = []
    for length, items_dict in itemsets.items():
        if length > 0:  # Skip empty itemset
            for itemset in items_dict.keys():
                all_itemsets.append(itemset)

    return all_itemsets


def save_elbow(dataset_name: str, elbow_value: float):
    """Save elbow value to Elbow_{dataset}.txt"""
    filepath = os.path.join(DATASETS_DIR, dataset_name, f'Elbow_{dataset_name}.txt')
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"{elbow_value}")
    print(f"  Saved elbow value to {filepath}")


def save_itemsets(dataset_name: str, itemsets: list[tuple]):
    """Save itemsets to FI_{dataset}.txt (one per line, space-separated)"""
    filepath = os.path.join(DATASETS_DIR, dataset_name, f'FI_{dataset_name}.txt')
    with open(filepath, 'w', encoding='utf-8') as f:
        for itemset in itemsets:
            f.write(' '.join(itemset) + '\n')
    print(f"  Saved {len(itemsets)} itemsets to {filepath}")


def process_dataset(dataset_name: str, force: bool = False):
    """Process a single dataset: elbow detection + itemset generation."""
    print(f"\n{'='*60}")
    print(f"Processing: {dataset_name}")
    print('='*60)

    elbow_file = os.path.join(DATASETS_DIR, dataset_name, f'Elbow_{dataset_name}.txt')
    fi_file = os.path.join(DATASETS_DIR, dataset_name, f'FI_{dataset_name}.txt')

    # Check if already processed
    if not force and os.path.exists(elbow_file) and os.path.exists(fi_file):
        print(f"  Already processed. Use --force to regenerate.")
        with open(elbow_file, 'r') as f:
            elbow = float(f.read().strip())
        print(f"  Existing elbow value: {elbow}")
        return

    # Load transactions
    print("  Loading transactions...")
    transactions = load_transactions(dataset_name)
    print(f"  Loaded {len(transactions)} transactions")

    # Detect elbow
    print("  Detecting elbow point...")
    elbow = detect_elbow(transactions, dataset_name)
    print(f"  Elbow detected at support = {elbow:.4f}")
    save_elbow(dataset_name, elbow)

    # Generate itemsets
    print("  Generating frequent itemsets...")
    itemsets = generate_itemsets(transactions, elbow)
    print(f"  Generated {len(itemsets)} itemsets")
    save_itemsets(dataset_name, itemsets)


def main():
    parser = argparse.ArgumentParser(description='Preprocess datasets for embedding benchmarks')
    parser.add_argument('--dataset', type=str, choices=list(SUPPORT_RANGES.keys()),
                        help='Process specific dataset (default: all)')
    parser.add_argument('--force', action='store_true',
                        help='Force regeneration even if files exist')
    args = parser.parse_args()

    if args.dataset:
        datasets = [args.dataset]
    else:
        datasets = list(SUPPORT_RANGES.keys())

    print("Phase 1: Preprocessing - Elbow Detection & Frequent Itemset Generation")
    print(f"Datasets to process: {datasets}")

    for dataset in datasets:
        process_dataset(dataset, force=args.force)

    print("\n" + "="*60)
    print("Preprocessing complete!")
    print("="*60)


if __name__ == '__main__':
    main()
