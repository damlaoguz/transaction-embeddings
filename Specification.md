# Project Specification: Transaction Embeddings & Benchmarks

## 1\. Project Overview

This project aims to benchmark custom embedding methods (`Fiat`, `Mate`, `Fate`) against standard baselines (`Word2Vec`, `Doc2Vec`) on transactional datasets. The pipeline includes preprocessing (frequent itemset mining), embedding generation (using custom CUDA kernels), and rigorous evaluation via clustering and classification.

## 2\. Directory Structure & Data

The project root is already established. The agent must respect the following structure:

```text
/
├── datasets/
│   ├── food/
│   │   ├── food.txt       # Labeled data (Labels: yes/no)
│   │   └── TR_food.txt    # Transactions only
│   ├── mushrooms/
│   │   ├── mushrooms.txt  # Labeled data (Labels: 1/2)
│   │   └── TR_mushrooms.txt
│   ├── retail/
│   │   ├── retail.txt     # Labeled data (Labels: uk/other)
│   │   └── TR_retail.txt
│   └── snippets/
│       ├── snippets.txt   # Labeled data (8 categories)
│       └── TR_snippets.txt
├── methods/
│   ├── fate.py            # Custom Attention-based method
│   ├── fiat.py            # Custom Doc2Vec extension (CUDA)
│   ├── mate.py            # Custom Doc2Vec extension (CUDA)
│   └── ...                # Standard baselines (Word2Vec, Doc2Vec)
├── results/
│   └── {timestamp}/       # Generated at runtime
│       ├── clustering/
│       └── svm/
```

### Data Handling Rules

  * **Row Alignment:** `TR_{name}.txt` and `{name}.txt` are strictly line-synchronized. Line $N$ in the transaction file corresponds to the label in Line $N$ of the dataset file.
  * **Label Parsing:**
      * **Food:** Binary (`yes`, `no`)
      * **Mushrooms:** Binary (`1`, `2`)
      * **Retail:** Binary (`uk`, `others`)
      * **Snippets:** Multiclass (8 distinct string labels)

### More rules

Write documentation, like README.md for the steps. The filenames don't give a clue, so a solid documentation can help to figure out what we used to do if we revisit this in a month. When something changes in the steps, update the README. 

## 3\. Phase 1: Preprocessing (Frequent Itemsets)

**Tool:** `efficient_apriori` (Python library).

### Task 1.1: Automated Elbow Detection

Create a script to determine the optimal `min_support` threshold.

1.  Iterate support values downwards; the problem here is the mushrooms dataset. While for others you can use start=0.02, end=0.001, step=0.002, for mushroom, consider start=0.2, end=0.1, step=0.02 
2.  Detect the "Elbow" point where the number of frequent itemsets begins to explode exponentially.
3.  **Output:** Save this float value to `datasets/{dirname}/Elbow_{dirname}.txt`.

### Task 1.2: Itemset Generation

Using the support value found in the previous step:

1.  Generate Frequent Itemsets (FIs).
2.  **Output:** Write FIs to `datasets/{dirname}/FI_{dirname}.txt` (one itemset per line, items separated by spaces).

## 4\. Phase 2: Embedding Generation (Methods)

**Input:** `TR_{dirname}.txt` and `FI_{dirname}.txt`.
**Output:** A serialized object (e.g., `.npy`, `.pkl`, or Gensim model) mapping **Transaction ID -\> Vector**.

### Algorithms

1.  **Baselines:**
      * **Word2Vec:** Standard implementation. **Crucial:** Must aggregate item embeddings (e.g., Mean/Average) to produce a single *Transaction Vector*. Can we save them like doc2vec's model? Read fate_optimized and make sure this is fast. 
      * **Doc2Vec (PV-DM & PV-DBOW):** Standard implementation.
2.  **Custom Methods:**
      * **Fiat & Mate:** Extend Doc2Vec. Use custom CUDA kernels. These support native model saving. Use the optimized versions (mate_optimized.py and fiat_optimized.py)
      * **Fate:** Attention-based wrapper over Word2Vec. - Use the optimized version, fate_optimized.
          * *Constraint:* Does not support native Doc2Vec-style saving. Can we save them like doc2vec's model?
          * *Requirement:* Implement a custom save method to persist the calculated **Weighted Average Transaction Embeddings** to disk for the evaluation phase.

### Hyperparameter Sweep

Run all methods with the following grid:

  * **Vector Sizes:** `[64, 128, 256]`
  * **Min Counts:** `[1, 2]`
  * **Negative Samples:** `[5, 10]`
  * **Epochs:** `100` (Fixed)

## 5\. Phase 3: Evaluation & Benchmarking

All results must be saved under `results/{timestamp}/`.

### Task 3.1: Unsupervised Clustering

**Input:** Embedded Transaction Vectors.
**Algorithms:**

1.  K-Means
2.  Spherical K-Means
3.  DBScan
4.  Agglomerative Clustering
5.  Gaussian Mixture Models (GMM)
6.  GMM (PCA + Diagonal Covariance)

**Metrics:**

  * Silhouette Score
  * Adjusted Rand Index (ARI)
  * V-Measure
  * Adjusted Mutual Info (AMI)
  * Homogeneity Score
  * Completeness Score
  * Calinski-Harabasz Score
  * Davies-Bouldin Score
  * `n_clusters_found`

**Output:** `results/{timestamp}/clustering/{method}_{size}_{minc}_{neg}.csv`

### Task 3.2: Supervised Classification (SVM)

**Input:** Embedded Transaction Vectors + Labels from `{dataset}.txt`.
**Validation Strategy:** **5-Fold Cross-Validation** (to calculate Standard Deviation).

**Kernels:** `['linear', 'rbf', 'poly']`

**Metrics:**

  * Accuracy (Mean & Std)
  * Precision (Mean & Std - Weighted)
  * Recall (Mean & Std - Weighted)
  * F1-Score (Mean & Std - Weighted)

**Output:** `results/{timestamp}/svm/{method}_{size}_{minc}_{neg}.csv`
**CSV Columns:**
`kernel, n_classes, classification_type, accuracy, precision, recall, f1, accuracy_std, precision_std, recall_std, f1_std, embedding_dim, dataset`

## 6\. Execution Flow

The main entry point script should:

1.  Check for existing `Elbow` and `FI` files; generate if missing.
2.  Iterate through Datasets -\> Methods -\> Hyperparameters.
3.  Train Model.
4.  Generate/Extract Transaction Embeddings.
5.  Run Clustering Benchmarks (Save CSV).
6.  Run SVM Benchmarks (Save CSV).
7.  Clean up large models from memory before next iteration.