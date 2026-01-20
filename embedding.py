"""
Phase 2: Embedding Generation

Generates transaction embeddings using various methods:
- Baselines: CITE, Doc2Vec (PV-DM, PV-DBOW)
- Custom: FIAT, MATE, FATE (CUDA-accelerated)

All embeddings are saved as .npy files for fast loading during evaluation.

Usage:
    python embedding.py [--dataset DATASET] [--method METHOD]

    If no dataset/method specified, runs all combinations.
"""

import os
import sys
import argparse
import numpy as np
from itertools import product

# Gensim imports
from gensim.models import Word2Vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

# Custom method imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'methods'))
from methods.fiat_optimized import FIAT, TaggedTransaction
from methods.mate_optimized import MATE
from methods.fate_optimized import FATE

# Configuration
DATASETS_DIR = 'datasets'
EMBEDDINGS_DIR = 'embeddings'

DATASETS = ['food', 'mushrooms', 'retail', 'snippets']
METHODS = ['word2vec', 'doc2vec_dm', 'doc2vec_dbow', 'fiat', 'mate', 'fate']

# Hyperparameter grid
VECTOR_SIZES = [64, 128, 256]
MIN_COUNTS = [1, 2]
NEGATIVES = [5, 10]
EPOCHS = 100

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


def load_transactions(dataset_name: str) -> list[list[str]]:
    """Load transactions from TR_{dataset}.txt file."""
    filepath = os.path.join(DATASETS_DIR, dataset_name, f'TR_{dataset_name}.txt')
    transactions = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            items = line.strip().split()
            if items:
                transactions.append(items)
    return transactions


def load_frequent_itemsets(dataset_name: str) -> list[tuple]:
    """Load frequent itemsets from FI_{dataset}.txt file."""
    filepath = os.path.join(DATASETS_DIR, dataset_name, f'FI_{dataset_name}.txt')
    itemsets = []
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                items = tuple(line.strip().split())
                if items:
                    itemsets.append(items)
    return itemsets


def get_embedding_path(dataset: str, method: str, vector_size: int,
                       min_count: int, negative: int,
                       weights: tuple = None) -> str:
    """Generate embedding file path."""
    dir_path = os.path.join(EMBEDDINGS_DIR, dataset)
    os.makedirs(dir_path, exist_ok=True)

    if method == 'mate' and weights:
        w_dv, w_wv, w_meta = weights
        filename = f"{method}_vs{vector_size}_mc{min_count}_neg{negative}_w{w_dv:.2f}_{w_wv:.2f}_{w_meta:.2f}.npy"
    else:
        filename = f"{method}_vs{vector_size}_mc{min_count}_neg{negative}.npy"
    return os.path.join(dir_path, filename)


def train_word2vec(transactions: list[list[str]], vector_size: int,
                   min_count: int, negative: int, epochs: int) -> np.ndarray:
    """Train Word2Vec and return mean embeddings for each transaction."""
    model = Word2Vec(
        sentences=transactions,
        vector_size=vector_size,
        min_count=min_count,
        negative=negative,
        epochs=epochs,
        workers=4
    )

    # Compute mean embedding for each transaction
    embeddings = np.zeros((len(transactions), vector_size), dtype=np.float32)
    for i, transaction in enumerate(transactions):
        vectors = [model.wv[item] for item in transaction if item in model.wv]
        if vectors:
            embeddings[i] = np.mean(vectors, axis=0)

    return embeddings


def train_doc2vec(transactions: list[list[str]], vector_size: int,
                  min_count: int, negative: int, epochs: int,
                  dm: int) -> np.ndarray:
    """Train Doc2Vec (dm=1 for PV-DM, dm=0 for PV-DBOW) and return embeddings."""
    # Prepare tagged documents
    tagged_docs = [TaggedDocument(words=t, tags=[i]) for i, t in enumerate(transactions)]

    model = Doc2Vec(
        documents=tagged_docs,
        vector_size=vector_size,
        min_count=min_count,
        negative=negative,
        epochs=epochs,
        dm=dm,
        workers=4
    )

    # Extract embeddings
    embeddings = np.array([model.dv[i] for i in range(len(transactions))], dtype=np.float32)
    return embeddings


def train_fiat(transactions: list[list[str]], frequent_itemsets: list[tuple],
               vector_size: int, min_count: int, negative: int,
               epochs: int) -> np.ndarray:
    """Train FIAT model and return embeddings."""
    # Prepare tagged transactions with meta_words (frequent itemsets as lists)
    tagged_trans = []
    for i, trans in enumerate(transactions):
        # Find which FIs are contained in this transaction
        trans_set = set(trans)
        meta_words = [list(fi) for fi in frequent_itemsets if set(fi).issubset(trans_set)]
        tagged_trans.append(TaggedTransaction(words=trans, tags=[i], meta_words=meta_words))

    model = FIAT(
        vector_size=vector_size,
        min_count=min_count,
        negative=negative,
        epochs=epochs,
        workers=4
    )

    model.build_vocab(tagged_trans)
    model.train(tagged_trans, epochs=epochs)

    # Extract embeddings
    embeddings = np.array([model.dv[i] for i in range(len(transactions))], dtype=np.float32)
    return embeddings


def train_mate(transactions: list[list[str]], frequent_itemsets: list[tuple],
               vector_size: int, min_count: int, negative: int,
               epochs: int, weights: tuple = (0.33, 0.33, 0.33)) -> np.ndarray:
    """Train MATE model and return embeddings."""
    w_dv, w_wv, w_meta = weights

    # Convert FIs to string identifiers for MATE's meta vocabulary
    fi_to_str = {fi: '_'.join(fi) for fi in frequent_itemsets}

    # Prepare tagged transactions with meta_words (FI string identifiers)
    tagged_trans = []
    for i, trans in enumerate(transactions):
        trans_set = set(trans)
        meta_words = [fi_to_str[fi] for fi in frequent_itemsets if set(fi).issubset(trans_set)]
        tagged_trans.append(TaggedTransaction(words=trans, tags=[i], meta_words=meta_words))

    model = MATE(
        vector_size=vector_size,
        min_count=min_count,
        negative=negative,
        epochs=epochs,
        workers=4,
        w_dv=w_dv,
        w_wv=w_wv,
        w_meta=w_meta
    )

    model.build_vocab(tagged_trans)
    model.train(tagged_trans, epochs=epochs)

    # Extract embeddings
    embeddings = np.array([model.dv[i] for i in range(len(transactions))], dtype=np.float32)
    return embeddings


def train_fate(transactions: list[list[str]], frequent_itemsets: list[tuple],
               vector_size: int, min_count: int, negative: int,
               epochs: int) -> np.ndarray:
    """Train FATE model and return embeddings."""
    model = FATE(
        vector_size=vector_size,
        min_count=min_count,
        negative=negative,
        epochs=epochs,
        workers=4
    )

    model.build_vocab_and_train(transactions)
    model.set_frequent_itemsets(frequent_itemsets)

    # Get attention-based embeddings
    embeddings = model.get_embeddings(transactions, method='attention')
    return embeddings


def train_and_save(dataset: str, method: str, vector_size: int,
                   min_count: int, negative: int, force: bool = False,
                   weights: tuple = None) -> bool:
    """Train a single model and save embeddings."""
    output_path = get_embedding_path(dataset, method, vector_size, min_count, negative, weights)

    # Skip if already exists
    if not force and os.path.exists(output_path):
        print(f"  [SKIP] Already exists")
        return True

    if method == 'mate' and weights:
        print(f"  Training {method} (vs={vector_size}, mc={min_count}, neg={negative}, w={weights})...")
    else:
        print(f"  Training {method} (vs={vector_size}, mc={min_count}, neg={negative})...")

    try:
        transactions = load_transactions(dataset)
        frequent_itemsets = load_frequent_itemsets(dataset)

        if method == 'word2vec':
            embeddings = train_word2vec(transactions, vector_size, min_count, negative, EPOCHS)
        elif method == 'doc2vec_dm':
            embeddings = train_doc2vec(transactions, vector_size, min_count, negative, EPOCHS, dm=1)
        elif method == 'doc2vec_dbow':
            embeddings = train_doc2vec(transactions, vector_size, min_count, negative, EPOCHS, dm=0)
        elif method == 'fiat':
            embeddings = train_fiat(transactions, frequent_itemsets, vector_size, min_count, negative, EPOCHS)
        elif method == 'mate':
            embeddings = train_mate(transactions, frequent_itemsets, vector_size, min_count, negative, EPOCHS, weights)
        elif method == 'fate':
            embeddings = train_fate(transactions, frequent_itemsets, vector_size, min_count, negative, EPOCHS)
        else:
            print(f"  [ERROR] Unknown method: {method}")
            return False

        # Save embeddings
        np.save(output_path, embeddings)
        print(f"  [SAVED] {output_path} - shape: {embeddings.shape}")
        return True

    except Exception as e:
        print(f"  [ERROR] {method}: {e}")
        return False


def process_dataset(dataset: str, methods: list[str], force: bool = False):
    """Process all hyperparameter combinations for a dataset."""
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset}")
    print('='*60)

    # Check prerequisites
    fi_path = os.path.join(DATASETS_DIR, dataset, f'FI_{dataset}.txt')
    if not os.path.exists(fi_path):
        print(f"  [ERROR] FI file not found: {fi_path}")
        print(f"  Run preprocessing.py first!")
        return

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
                    print(f"\n[{count}/{total}] {dataset}/{method}")
                    train_and_save(dataset, method, vs, mc, neg, force, weights)
            else:
                count += 1
                print(f"\n[{count}/{total}] {dataset}/{method}")
                train_and_save(dataset, method, vs, mc, neg, force)


def main():
    parser = argparse.ArgumentParser(description='Generate transaction embeddings')
    parser.add_argument('--dataset', type=str, choices=DATASETS,
                        help='Process specific dataset (default: all)')
    parser.add_argument('--method', type=str, choices=METHODS,
                        help='Use specific method (default: all)')
    parser.add_argument('--force', action='store_true',
                        help='Force regeneration even if files exist')
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else DATASETS
    methods = [args.method] if args.method else METHODS

    print("Phase 2: Embedding Generation")
    print(f"Datasets: {datasets}")
    print(f"Methods: {methods}")
    print(f"Hyperparameter grid: vs={VECTOR_SIZES}, mc={MIN_COUNTS}, neg={NEGATIVES}")
    print(f"Epochs: {EPOCHS}")

    for dataset in datasets:
        process_dataset(dataset, methods, force=args.force)

    print("\n" + "="*60)
    print("Embedding generation complete!")
    print("="*60)


if __name__ == '__main__':
    main()
