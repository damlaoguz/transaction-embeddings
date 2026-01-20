import numpy as np
import math
from gensim import models
from collections import defaultdict

class FATE:
    """
    FATE: Frequent itemset Attention for Transaction Embedding
    
    Optimized version with:
    1. Pre-computed frequent item index for O(1) lookup
    2. Vectorized numpy operations for embedding computation
    3. Batch processing support

    Word2Vec-based transaction embedder with attention mechanism using frequent itemsets.

    Provides three embedding methods:
    1. Simple averaging
    2. Support-weighted averaging
    3. Attention-based using frequent itemsets as queries

    Unlike FIAT which integrates frequent itemsets into training, FATE uses
    Word2Vec for training and applies frequent itemset-based attention during
    the embedding extraction phase.
    """

    def __init__(self, vector_size=50, min_count=1, epochs=40, workers=4, negative=5):
        """
        Initialize FATE.
        
        Parameters:
        -----------
        vector_size : int
            Dimensionality of word vectors
        min_count : int
            Minimum word frequency for Word2Vec
        epochs : int
            Training epochs for Word2Vec
        workers : int
            Number of worker threads
        negative : int
            Number of negative samples for Word2Vec
        """
        self.vector_size = vector_size
        self.min_count = min_count
        self.epochs = epochs
        self.workers = workers
        self.negative = negative
        
        self.w2v_model = None
        self.support_scores = {}
        self.frequent_itemsets = set()
        self.frequent_items_index = set()  # NEW: O(1) lookup for items in any FI
        self.is_trained = False
        
    def build_vocab_and_train(self, transactions):
        """
        Build vocabulary and train Word2Vec model from transactions.
        
        Parameters:
        -----------
        transactions : list of list of str
            List of transactions, each transaction is a list of items
        """
        # Calculate support scores
        self.support_scores = defaultdict(int)
        for transaction in transactions:
            for item in transaction:
                self.support_scores[item] += 1
        
        # Normalize support scores
        max_support = max(self.support_scores.values()) if self.support_scores else 1
        for item in self.support_scores:
            self.support_scores[item] /= max_support
            
        # Train Word2Vec
        self.w2v_model = models.Word2Vec(
            sentences=transactions,
            vector_size=self.vector_size,
            min_count=self.min_count,
            epochs=self.epochs,
            workers=self.workers,
            negative=self.negative
        )
        
        self.is_trained = True
        print(f"Word2Vec model trained with {len(self.w2v_model.wv.index_to_key)} words")
        
    def set_frequent_itemsets(self, frequent_itemsets):
        """
        Set frequent itemsets for attention mechanism.
        
        Optimized: builds an index of all items appearing in any frequent itemset
        for O(1) lookup instead of O(F) per item.
        
        Parameters:
        -----------
        frequent_itemsets : list or set
            Collection of frequent itemsets (tuples or lists)
        """
        # Convert to set of tuples for fast lookup
        self.frequent_itemsets = set()
        self.frequent_items_index = set()  # OPTIMIZATION: flat index of all FI items
        
        for itemset in frequent_itemsets:
            if isinstance(itemset, (list, tuple)):
                itemset_tuple = tuple(itemset)
                self.frequent_itemsets.add(itemset_tuple)
                # Add all items to the flat index
                for item in itemset:
                    self.frequent_items_index.add(item)
            else:
                self.frequent_itemsets.add((itemset,))
                self.frequent_items_index.add(itemset)
                
        print(f"Loaded {len(self.frequent_itemsets)} frequent itemsets")
        print(f"Built index of {len(self.frequent_items_index)} unique frequent items")
        
    def embed_transactions_simple(self, transactions):
        """
        Create transaction embeddings using simple averaging.
        
        Optimized with numpy vectorization.
        
        Parameters:
        -----------
        transactions : list of list of str
            Transactions to embed
            
        Returns:
        --------
        embeddings : np.ndarray
            Array of transaction embeddings
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call build_vocab_and_train() first.")
        
        embeddings = np.zeros((len(transactions), self.vector_size), dtype=np.float32)
        
        for i, transaction in enumerate(transactions):
            # Filter items that exist in vocabulary
            valid_items = [item for item in transaction if item in self.w2v_model.wv]
            
            if valid_items:
                # Vectorized: stack and mean
                vectors = np.stack([self.w2v_model.wv[item] for item in valid_items])
                embeddings[i] = vectors.mean(axis=0)
            # else: already zeros
            
        return embeddings
        
    def embed_transactions_support_weighted(self, transactions):
        """
        Create transaction embeddings using support-weighted averaging.
        
        Optimized with numpy vectorization.
        
        Parameters:
        -----------
        transactions : list of list of str
            Transactions to embed
            
        Returns:
        --------
        embeddings : np.ndarray
            Array of transaction embeddings
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call build_vocab_and_train() first.")
        
        embeddings = np.zeros((len(transactions), self.vector_size), dtype=np.float32)
        
        for i, transaction in enumerate(transactions):
            # Filter items that exist in vocabulary
            valid_items = [item for item in transaction if item in self.w2v_model.wv]
            
            if valid_items:
                # Get weights and vectors
                weights = np.array([self.support_scores.get(item, 0) for item in valid_items])
                vectors = np.stack([self.w2v_model.wv[item] for item in valid_items])
                
                # Weighted average
                weight_sum = weights.sum()
                if weight_sum > 0:
                    embeddings[i] = (weights[:, None] * vectors).sum(axis=0) / (weight_sum * len(valid_items))
                else:
                    embeddings[i] = vectors.mean(axis=0)
            # else: already zeros
            
        return embeddings
        
    def embed_transactions_attention(self, transactions):
        """
        Create transaction embeddings using attention mechanism with frequent itemsets.
        
        Optimized version:
        - O(1) frequent item lookup using pre-built index (was O(F) per item)
        - Vectorized numpy operations
        
        Parameters:
        -----------
        transactions : list of list of str
            Transactions to embed
            
        Returns:
        --------
        embeddings : np.ndarray
            Array of transaction embeddings
        attention_weights : list of np.ndarray
            Attention weights for each transaction
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call build_vocab_and_train() first.")
        
        embeddings = np.zeros((len(transactions), self.vector_size), dtype=np.float32)
        attention_weights = []
        
        sqrt_d = math.sqrt(self.vector_size)
        
        for i, transaction in enumerate(transactions):
            # Filter items that exist in vocabulary
            valid_items = [item for item in transaction if item in self.w2v_model.wv]
            
            if not valid_items:
                attention_weights.append(np.array([]))
                continue
            
            # =================================================================
            # OPTIMIZATION: O(1) lookup instead of O(F) per item
            # =================================================================
            # Find frequent items using pre-built index (set lookup is O(1))
            freq_items = [item for item in valid_items if item in self.frequent_items_index]
            
            # Build query vector
            if freq_items:
                # Vectorized average of frequent item embeddings
                freq_vectors = np.stack([self.w2v_model.wv[item] for item in freq_items])
                query = freq_vectors.mean(axis=0)
            else:
                # No frequent items - zero query (leads to uniform attention)
                query = np.zeros(self.vector_size, dtype=np.float32)
            
            # =================================================================
            # VECTORIZED attention computation
            # =================================================================
            # Stack key vectors (all items in transaction)
            key_matrix = np.stack([self.w2v_model.wv[item] for item in valid_items])
            
            # Compute attention scores: (N,d) @ (d,) -> (N,)
            scores = (key_matrix @ query) / sqrt_d
            
            # Stable softmax
            scores_shifted = scores - scores.max()
            exp_scores = np.exp(scores_shifted)
            weights = exp_scores / exp_scores.sum()
            
            # Weighted transaction embedding: (N,1) * (N,d) -> sum -> (d,)
            embeddings[i] = (weights[:, None] * key_matrix).sum(axis=0)
            attention_weights.append(weights)
            
        return embeddings, attention_weights
    
    def embed_transactions_attention_batch(self, transactions, batch_size=1000):
        """
        Batch version of attention embedding for very large transaction sets.
        
        Parameters:
        -----------
        transactions : list of list of str
            Transactions to embed
        batch_size : int
            Number of transactions to process at once
            
        Returns:
        --------
        embeddings : np.ndarray
            Array of transaction embeddings
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call build_vocab_and_train() first.")
        
        n_transactions = len(transactions)
        embeddings = np.zeros((n_transactions, self.vector_size), dtype=np.float32)
        
        for start in range(0, n_transactions, batch_size):
            end = min(start + batch_size, n_transactions)
            batch = transactions[start:end]
            batch_emb, _ = self.embed_transactions_attention(batch)
            embeddings[start:end] = batch_emb
            
            if end % (batch_size * 10) == 0:
                print(f"Processed {end}/{n_transactions} transactions")
                
        return embeddings
        
    def get_embeddings(self, transactions, method='attention'):
        """
        Get transaction embeddings using specified method.
        
        Parameters:
        -----------
        transactions : list of list of str
            Transactions to embed
        method : str
            Embedding method: 'simple', 'support_weighted', or 'attention'
            
        Returns:
        --------
        embeddings : np.ndarray
            Array of transaction embeddings
        """
        if method == 'simple':
            return self.embed_transactions_simple(transactions)
        elif method == 'support_weighted':
            return self.embed_transactions_support_weighted(transactions)
        elif method == 'attention':
            embeddings, _ = self.embed_transactions_attention(transactions)
            return embeddings
        else:
            raise ValueError(f"Unknown method: {method}. Use 'simple', 'support_weighted', or 'attention'")
            
    def save_model(self, filepath):
        """Save the Word2Vec model."""
        if self.w2v_model:
            self.w2v_model.save(filepath)
            print(f"Model saved to {filepath}")
        else:
            print("No model to save")
            
    def load_model(self, filepath):
        """Load a Word2Vec model."""
        self.w2v_model = models.Word2Vec.load(filepath)
        self.is_trained = True
        print(f"Model loaded from {filepath}")


# Example usage and utility functions
def load_frequent_itemsets_from_file(filepath):
    """
    Load frequent itemsets from file.
    Expected format: each line contains items separated by spaces, optionally with support after ':'
    """
    frequent_itemsets = []
    try:
        with open(filepath, 'r') as file:
            for line in file:
                # Handle format "item1 item2:support" or just "item1 item2"
                parts = line.strip().split(":")
                if len(parts) > 1:
                    items = tuple(parts[0].strip().split())
                else:
                    items = tuple(line.strip().split())
                    
                if items:  # Only add non-empty itemsets
                    frequent_itemsets.append(items)
                    
    except FileNotFoundError:
        print(f"Warning: File {filepath} not found")
        
    return frequent_itemsets


def load_labeled_transactions(filepath):
    """
    Load transactions with labels.
    Expected format: "label item1 item2 item3 ..."
    """
    transactions = []
    labels = []
    
    try:
        with open(filepath, 'r') as file:
            for line in file:
                parts = line.strip().split()
                if len(parts) > 1:
                    label = parts[0]
                    transaction = parts[1:]
                    
                    labels.append(label)
                    transactions.append(transaction)
                    
    except FileNotFoundError:
        print(f"Error: File {filepath} not found")
        
    return transactions, labels


# Example usage
if __name__ == "__main__":
    # Example with dummy data
    transactions = [
        ['apple', 'banana', 'milk'],
        ['apple', 'bread'],
        ['banana', 'milk', 'eggs'],
        ['apple', 'banana', 'bread', 'milk']
    ]
    
    # Create embedder
    embedder = FATE(vector_size=10)
    
    # Train on transactions
    embedder.build_vocab_and_train(transactions)
    
    # Set some frequent itemsets
    frequent_itemsets = [('apple', 'banana'), ('milk',)]
    embedder.set_frequent_itemsets(frequent_itemsets)
    
    # Get embeddings using different methods
    simple_emb = embedder.get_embeddings(transactions, method='simple')
    attention_emb = embedder.get_embeddings(transactions, method='attention')
    
    print(f"Simple embeddings shape: {simple_emb.shape}")
    print(f"Attention embeddings shape: {attention_emb.shape}")


# Backwards compatibility alias
AttentionEmbedder = FATE
