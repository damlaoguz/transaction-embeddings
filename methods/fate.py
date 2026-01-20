import numpy as np
import math
from gensim import models
from collections import defaultdict

class FATE:
    """
    FATE: Frequent itemset Attention for Transaction Embedding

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
        """
        self.vector_size = vector_size
        self.min_count = min_count
        self.epochs = epochs
        self.workers = workers
        self.negative = negative
        
        self.w2v_model = None
        self.support_scores = {}
        self.frequent_itemsets = set()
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
        
        Parameters:
        -----------
        frequent_itemsets : list or set
            Collection of frequent itemsets (tuples or lists)
        """
        # Convert to set of tuples for fast lookup
        self.frequent_itemsets = set()
        for itemset in frequent_itemsets:
            if isinstance(itemset, (list, tuple)):
                self.frequent_itemsets.add(tuple(itemset))
            else:
                self.frequent_itemsets.add((itemset,))  # Single item
                
        print(f"Loaded {len(self.frequent_itemsets)} frequent itemsets")
        
    def embed_transactions_simple(self, transactions):
        """
        Create transaction embeddings using simple averaging.
        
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
            
        embeddings = []
        for transaction in transactions:
            # Filter items that exist in vocabulary
            valid_items = [item for item in transaction if item in self.w2v_model.wv]
            
            if valid_items:
                # Simple average
                embedding = np.mean([self.w2v_model.wv[item] for item in valid_items], axis=0)
            else:
                # Empty transaction - zero vector
                embedding = np.zeros(self.vector_size)
                
            embeddings.append(embedding)
            
        return np.array(embeddings)
        
    def embed_transactions_support_weighted(self, transactions):
        """
        Create transaction embeddings using support-weighted averaging.
        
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
            
        embeddings = []
        for transaction in transactions:
            # Filter items that exist in vocabulary
            valid_items = [item for item in transaction if item in self.w2v_model.wv]
            
            if valid_items:
                # Get weights and vectors
                weights = [self.support_scores.get(item, 0) for item in valid_items]
                vectors = [self.w2v_model.wv[item] for item in valid_items]
                
                # Weighted sum
                numerator = sum(w * v for w, v in zip(weights, vectors))
                denominator = sum(weights) * len(valid_items)
                
                if denominator > 0:
                    embedding = numerator / denominator
                else:
                    embedding = np.mean(vectors, axis=0)  # Fallback to simple average
            else:
                # Empty transaction - zero vector
                embedding = np.zeros(self.vector_size)
                
            embeddings.append(embedding)
            
        return np.array(embeddings)
        
    def embed_transactions_attention(self, transactions):
        """
        Create transaction embeddings using attention mechanism with frequent itemsets.
        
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
            
        embeddings = []
        attention_weights = []
        
        for transaction in transactions:
            # Filter items that exist in vocabulary
            valid_items = [item for item in transaction if item in self.w2v_model.wv]
            
            if not valid_items:
                # Empty transaction
                embeddings.append(np.zeros(self.vector_size))
                attention_weights.append(np.array([]))
                continue
                
            # Find frequent items in this transaction
            freq_items = []
            for item in valid_items:
                # Check if item appears as single-item frequent itemset
                if (item,) in self.frequent_itemsets:
                    freq_items.append(item)
                # Or check if item appears in any frequent itemset
                elif any(item in itemset for itemset in self.frequent_itemsets):
                    freq_items.append(item)
            
            # Build query vector
            if freq_items:
                # Average embeddings of frequent items
                query = np.mean([self.w2v_model.wv[item] for item in freq_items], axis=0)
            else:
                # No frequent items - zero query (leads to uniform attention)
                query = np.zeros(self.vector_size)
                
            # Stack key vectors (all items in transaction)
            key_matrix = np.stack([self.w2v_model.wv[item] for item in valid_items], axis=0)
            
            # Compute attention scores
            scores = (key_matrix @ query) / math.sqrt(self.vector_size)
            
            # Stable softmax
            exp_scores = np.exp(scores - np.max(scores))
            weights = exp_scores / exp_scores.sum()
            
            # Weighted transaction embedding
            embedding = (weights[:, None] * key_matrix).sum(axis=0)
            
            embeddings.append(embedding)
            attention_weights.append(weights)
            
        return np.array(embeddings), attention_weights
        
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
    embedder = AttentionEmbedder(vector_size=10)
    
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

    # from attention_embedder import AttentionEmbedder
    # from clustering_evaluation import evaluate_clusters

    # # Create and train embedder
    # embedder = FATE(vector_size=50)
    # embedder.build_vocab_and_train(transactions)
    # embedder.set_frequent_itemsets(frequent_itemsets)

    # # Get embeddings and evaluate
    # embeddings = embedder.get_embeddings(transactions, method='attention')
    # results = evaluate_clusters(embeddings, labels)


# Backwards compatibility alias
AttentionEmbedder = FATE