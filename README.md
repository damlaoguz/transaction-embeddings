# Transaction Embeddings Benchmark

Benchmarking custom embedding methods (Fiat, Mate, Fate) against standard baselines (Word2Vec, Doc2Vec) on transactional datasets.

## Datasets

| Dataset   | Labels         | Type        |
|-----------|----------------|-------------|
| food      | yes/no         | Binary      |
| mushrooms | 1/2            | Binary      |
| retail    | uk/others      | Binary      |
| snippets  | 8 categories   | Multiclass  |

Each dataset has:
- `{name}.txt` - Labeled data (label per line)
- `TR_{name}.txt` - Transactions (space-separated items per line)

## Execution Steps

### Phase 1: Preprocessing

Generate frequent itemsets for each dataset.

```bash
python preprocessing.py
```

This will:
1. Detect optimal min_support using the elbow method (Trans2Vec/Rousseau et al.)
2. Generate frequent itemsets at that support level
3. Save `Elbow_{dataset}.txt` and `FI_{dataset}.txt` in each dataset folder

Options:
- `--dataset NAME` - Process only one dataset
- `--force` - Regenerate even if files exist

### Phase 2: Embedding Generation

Generate transaction embeddings using all methods and hyperparameter combinations.

```bash
python embedding.py
```

This will:
1. Train each method (Word2Vec, Doc2Vec, FIAT, MATE, FATE)
2. Run through the full hyperparameter grid
3. Save embeddings as `.npy` files in `embeddings/{dataset}/`

Options:
- `--dataset NAME` - Process only one dataset
- `--method NAME` - Use only one method (word2vec, doc2vec_dm, doc2vec_dbow, fiat, mate, fate)
- `--force` - Regenerate even if files exist

Output: `embeddings/{dataset}/{method}_vs{size}_mc{mincount}_neg{negative}.npy`

### Phase 3: Evaluation

Evaluate embeddings using clustering and SVM classification.

```bash
python evaluation.py
```

This will:
1. Run clustering algorithms (K-Means, Spherical K-Means, DBSCAN, Agglomerative, GMM)
2. Run SVM classification with 5-fold cross-validation (linear, rbf, poly kernels)
3. Save results as CSV files in `results/{timestamp}/`

Options:
- `--dataset NAME` - Evaluate only one dataset
- `--method NAME` - Evaluate only one method

**Clustering Metrics:**
- Silhouette Score, ARI, V-Measure, AMI
- Homogeneity, Completeness
- Calinski-Harabasz, Davies-Bouldin

**SVM Metrics:**
- Accuracy, Precision, Recall, F1 (mean ± std from 5-fold CV)

## Methods

| Method  | Type     | Description                              |
|---------|----------|------------------------------------------|
| Word2Vec| Baseline | Mean of item embeddings                  |
| Doc2Vec | Baseline | PV-DM and PV-DBOW                        |
| Fiat    | Custom   | Doc2Vec extension with CUDA              |
| Mate    | Custom   | Doc2Vec extension with metadata (CUDA)   |
| Fate    | Custom   | Attention-based over Word2Vec            |

## Hyperparameter Grid

- Vector sizes: [64, 128, 256]
- Min counts: [1, 2]
- Negative samples: [5, 10]
- Epochs: 100 (fixed)

### MATE Weight Configurations

MATE has additional weight parameters (w_dv, w_wv, w_meta) that control the contribution of document vectors, word vectors, and metadata vectors. All 9 configurations are tested:

| Config | w_dv | w_wv | w_meta | Description |
|--------|------|------|--------|-------------|
| 1 | 0.33 | 0.33 | 0.33 | Equal weights |
| 2 | 0.80 | 0.10 | 0.10 | Document-heavy |
| 3 | 0.10 | 0.80 | 0.10 | Word-heavy |
| 4 | 0.10 | 0.10 | 0.80 | Metadata-heavy |
| 5 | 0.40 | 0.40 | 0.20 | Doc+Word heavy |
| 6 | 0.40 | 0.20 | 0.40 | Doc+Meta heavy |
| 7 | 0.20 | 0.40 | 0.40 | Word+Meta heavy |
| 8 | 0.50 | 0.50 | 0.00 | No metadata |
| 9 | 0.00 | 0.10 | 0.90 | Almost all metadata |

## Output Structure

```
embeddings/{dataset}/
├── {method}_vs{size}_mc{minc}_neg{neg}.npy
└── mate_vs{size}_mc{minc}_neg{neg}_w{dv}_{wv}_{meta}.npy  # MATE with weights

results/{timestamp}/
├── clustering/
│   └── {method}_vs{size}_mc{minc}_neg{neg}.csv
└── svm/
    └── {method}_vs{size}_mc{minc}_neg{neg}.csv
```

## Total Combinations per Dataset

| Method | Base (12) | × Weights | Total |
|--------|-----------|-----------|-------|
| word2vec | 12 | - | 12 |
| doc2vec_dm | 12 | - | 12 |
| doc2vec_dbow | 12 | - | 12 |
| fiat | 12 | - | 12 |
| mate | 12 | × 9 | 108 |
| fate | 12 | - | 12 |
| **Total** | | | **168** |
