import numpy as np
import cupy as cp # Use cupy for GPU acceleration
from cupy import cuda
from gensim.models.doc2vec import Doc2Vec
from gensim.models.keyedvectors import KeyedVectors
import random
from collections import Counter

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Optimized CUDA kernel for FIAT with pre-computed attention scores
# Key optimizations:
# 1. Pre-compute attention scores for ALL words once (not per position)
# 2. Pre-compute word sum for fallback case
# 3. For each position: just exclude current word from pre-computed scores
# This reduces attention from O(N^2 * M) to O(N * M) + O(N^2) softmax
doc_training_kernel = cp.RawKernel(r'''
__device__ float clamp_gradient(float value, float min_val, float max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

extern "C" __global__
void train_doc_parallel(
    float* wv_vectors, float* dv_vectors,
    int* doc_word_indices, int* doc_word_counts,
    int* doc_meta_indices, int* doc_meta_counts,
    int* doc_tags, int* negative_samples_all, int* doc_order,
    float alpha, int vector_size, int negative_count,
    int max_words_per_doc, int max_meta_items, int num_docs,
    int vocab_size, int dv_size
) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_docs) return;
    
    int doc_id = doc_order[thread_id];
    if (doc_id >= num_docs) return;
    
    int doc_start = doc_id * max_words_per_doc;
    int meta_start = doc_id * max_meta_items;
    int word_count = doc_word_counts[doc_id];
    int meta_item_count = doc_meta_counts[doc_id];
    int doc_tag = doc_tags[doc_id];
    
    if (word_count <= 0 || doc_tag < 0 || doc_tag >= dv_size) return;
    
    // Vector size check
    if (vector_size > 512) {
        atomicAdd(&doc_tags[0], -999999);
        return;
    }
    
    // Fixed weights
    float w_dv = 0.2f;
    float w_wv = 0.8f;
    
    // Buffers
    float neu1[512];
    float neu1e[512];
    
    // =========================================================================
    // OPTIMIZATION 1: Pre-compute raw attention scores for ALL words ONCE
    // Attention score = sum of dot products with all meta items
    // This is O(N * M) instead of O(N^2 * M)
    // =========================================================================
    
    float raw_attention_scores[128];  // Pre-computed scores for each word
    int word_indices_cache[128];      // Cache of valid word indices
    int valid_word_count = 0;
    
    bool use_attention = (meta_item_count > 0 && word_count > 1);
    int actual_meta_count = (meta_item_count > 128) ? 128 : meta_item_count;
    
    // First pass: collect valid word indices and compute their attention scores
    for (int w = 0; w < word_count && valid_word_count < 128; w++) {
        int word_idx = doc_word_indices[doc_start + w];
        if (word_idx >= 0 && word_idx < vocab_size) {
            word_indices_cache[valid_word_count] = word_idx;
            
            if (use_attention) {
                // Compute attention score for this word (dot product with all meta items)
                float score = 0.0f;
                for (int m = 0; m < actual_meta_count; m++) {
                    int meta_idx = doc_meta_indices[meta_start + m];
                    if (meta_idx >= 0 && meta_idx < vocab_size) {
                        float dot = 0.0f;
                        for (int d = 0; d < vector_size; d++) {
                            dot += wv_vectors[word_idx * vector_size + d] * 
                                   wv_vectors[meta_idx * vector_size + d];
                        }
                        score += dot;
                    }
                }
                raw_attention_scores[valid_word_count] = score;
            }
            valid_word_count++;
        }
    }
    
    // =========================================================================
    // OPTIMIZATION 2: Pre-compute word sum for fallback case
    // =========================================================================
    
    float cached_word_sum[512];
    for (int i = 0; i < vector_size; i++) cached_word_sum[i] = 0.0f;
    
    for (int w = 0; w < valid_word_count; w++) {
        int word_idx = word_indices_cache[w];
        for (int i = 0; i < vector_size; i++) {
            cached_word_sum[i] += wv_vectors[word_idx * vector_size + i];
        }
    }
    
    // =========================================================================
    // MAIN TRAINING LOOP
    // =========================================================================
    
    for (int pos = 0; pos < valid_word_count; pos++) {
        int word_idx = word_indices_cache[pos];
        
        // Initialize hidden layer with document vector
        for (int i = 0; i < vector_size; i++) {
            neu1[i] = w_dv * dv_vectors[doc_tag * vector_size + i];
        }
        
        // Temporary storage for this position's attention weights
        float position_attention[128];
        int ctx_count = 0;
        
        if (use_attention && valid_word_count > 1) {
            // Compute softmax over context words (excluding current position)
            // Using pre-computed raw scores - just need to exclude current word
            
            // Find max for numerical stability (excluding current position)
            float max_score = -1e9f;
            for (int w = 0; w < valid_word_count; w++) {
                if (w != pos && raw_attention_scores[w] > max_score) {
                    max_score = raw_attention_scores[w];
                }
            }
            
            // Compute exp and sum (excluding current position)
            float exp_sum = 0.0f;
            for (int w = 0; w < valid_word_count; w++) {
                if (w != pos) {
                    position_attention[ctx_count] = expf(raw_attention_scores[w] - max_score);
                    exp_sum += position_attention[ctx_count];
                    ctx_count++;
                }
            }
            
            // Normalize and apply to hidden layer
            if (exp_sum > 1e-8f) {
                int ctx_idx = 0;
                for (int w = 0; w < valid_word_count; w++) {
                    if (w != pos) {
                        float weight = position_attention[ctx_idx] / (exp_sum + 1e-10f);
                        position_attention[ctx_idx] = weight;  // Store normalized weight for backprop
                        
                        int ctx_word_idx = word_indices_cache[w];
                        for (int d = 0; d < vector_size; d++) {
                            neu1[d] += w_wv * weight * wv_vectors[ctx_word_idx * vector_size + d];
                        }
                        ctx_idx++;
                    }
                }
            }
        } else if (valid_word_count > 1) {
            // Fallback: use pre-computed sum minus current word
            float inv_count = 1.0f / (float)(valid_word_count - 1);
            for (int i = 0; i < vector_size; i++) {
                float context_sum = cached_word_sum[i] - wv_vectors[word_idx * vector_size + i];
                neu1[i] += w_wv * context_sum * inv_count;
            }
            ctx_count = valid_word_count - 1;
            
            // Set uniform weights for backprop
            float uniform_weight = inv_count;
            for (int w = 0; w < ctx_count; w++) {
                position_attention[w] = uniform_weight;
            }
        }
        
        // Initialize error vector
        for (int i = 0; i < vector_size; i++) neu1e[i] = 0.0f;
        
        // --- Positive sample ---
        float dot = 0.0f;
        for (int i = 0; i < vector_size; i++) {
            dot += neu1[i] * wv_vectors[word_idx * vector_size + i];
        }
        float f = 1.0f / (1.0f + expf(-dot));
        float g = (1.0f - f) * alpha;
        
        for (int i = 0; i < vector_size; i++) {
            neu1e[i] += g * wv_vectors[word_idx * vector_size + i];
        }
        
        // --- Negative samples ---
        int neg_start = (thread_id * max_words_per_doc + pos) * negative_count;
        for (int neg = 0; neg < negative_count; neg++) {
            int neg_word_idx = negative_samples_all[neg_start + neg];
            if (neg_word_idx < 0 || neg_word_idx >= vocab_size) continue;
            
            dot = 0.0f;
            for (int i = 0; i < vector_size; i++) {
                dot += neu1[i] * wv_vectors[neg_word_idx * vector_size + i];
            }
            f = 1.0f / (1.0f + expf(-dot));
            g = (0.0f - f) * alpha;
            
            for (int i = 0; i < vector_size; i++) {
                neu1e[i] += g * wv_vectors[neg_word_idx * vector_size + i];
                float update = clamp_gradient(g * neu1[i], -0.1f, 0.1f);
                atomicAdd(&wv_vectors[neg_word_idx * vector_size + i], update);
            }
        }
        
        // =====================================================================
        // BACKPROPAGATION
        // =====================================================================
        
        // 1. Update document vector
        for (int i = 0; i < vector_size; i++) {
            float update = clamp_gradient(w_dv * neu1e[i], -0.1f, 0.1f);
            atomicAdd(&dv_vectors[doc_tag * vector_size + i], update);
        }
        
        // 2. Update context word vectors using stored attention weights
        if (ctx_count > 0) {
            int ctx_idx = 0;
            for (int w = 0; w < valid_word_count; w++) {
                if (w != pos) {
                    int ctx_word_idx = word_indices_cache[w];
                    float weight = position_attention[ctx_idx];
                    for (int d = 0; d < vector_size; d++) {
                        float update = clamp_gradient(w_wv * weight * neu1e[d], -0.1f, 0.1f);
                        atomicAdd(&wv_vectors[ctx_word_idx * vector_size + d], update);
                    }
                    ctx_idx++;
                }
            }
        }
    }
}
''', 'train_doc_parallel')


class TaggedTransaction:
    """
    A data class for FIAT transactions.

    Attributes:
        words: List of items in the transaction
        tags: Unique transaction ID(s)
        meta_words: List of frequent itemsets (each itemset is a list of items)
    """
    def __init__(self, words, tags, meta_words=None):
        self.words = words
        self.tags = tags
        self.meta_words = meta_words if meta_words is not None else []


class FIAT(Doc2Vec):
    """
    FIAT: Frequent Itemset Attention Training
    
    Optimized CUDA implementation with O(N*M) attention pre-computation.

    An advanced Doc2Vec model that uses frequent itemsets to create
    an attention mechanism for weighting transaction items during training.

    It maintains two embedding matrices:
    - D (self.dv): For document/transaction IDs
    - W (self.wv): For transaction items (includes items from frequent itemsets)

    The attention mechanism uses individual items from frequent itemsets
    to dynamically weight context words during training. Items in frequent
    itemsets guide which transaction items receive more attention.
    """
    def __init__(self, **kwargs):
        # We handle vocab building manually, so don't pass documents to parent
        kwargs.pop('documents', None)
        kwargs['dm'] = 1
        super().__init__(**kwargs)

    def build_vocab(self, corpus_iterable):
        """
        Builds vocabularies for documents (tags) and words.
        Individual items from frequent itemsets are already included in the main word vocabulary.
        """
        # Build the document and main word vocabs using the parent method
        super().build_vocab(corpus_iterable)
        print(f"Built vocabulary with {len(self.wv.index_to_key)} words and {len(self.dv.index_to_key)} documents.")

    def train(self, corpus_iterable, epochs=None):
        """
        Parallel CUDA training loop using optimized kernel with attention mechanism.
        """
        epochs_to_train = epochs if epochs is not None else self.epochs
        alpha = self.alpha
        min_alpha = self.min_alpha
        
        corpus_list = list(corpus_iterable)
        num_docs = len(corpus_list)
        
        # Find max words per doc for memory allocation
        max_words_per_doc = max(len(doc.words) for doc in corpus_list)
        
        # Calculate max individual items from all frequent itemsets
        max_meta_items = 0
        for doc in corpus_list:
            total_items = sum(len(itemset) for itemset in doc.meta_words)
            max_meta_items = max(max_meta_items, total_items)
        
        # Limit meta items to prevent kernel overflow
        if max_meta_items > 128:
            print(f"WARNING: Max meta items per doc ({max_meta_items}) > 128. Limiting to 128 for attention mechanism.")
            max_meta_items = 128
        
        print(f"Max words per doc: {max_words_per_doc}, Max meta items per doc: {max_meta_items}")
        print(f"Vector size: {self.vector_size}")
        
        # Safety check for vector size
        if self.vector_size > 512:
            raise ValueError(f"Vector size {self.vector_size} exceeds kernel limit of 512. Reduce vector_size or modify CUDA kernel.")
        elif self.vector_size > 256:
            print(f"WARNING: Vector size {self.vector_size} > 256. Kernel limit is 512.")
        
        # Move vectors to GPU
        print("--- Moving vectors to GPU ---")
        wv_vectors_gpu = cp.asarray(self.wv.vectors.flatten(), dtype=cp.float32)
        dv_vectors_gpu = cp.asarray(self.dv.vectors.flatten(), dtype=cp.float32)
        
        print(f"WV vectors shape: {self.wv.vectors.shape}, flattened: {wv_vectors_gpu.shape}")
        print(f"DV vectors shape: {self.dv.vectors.shape}, flattened: {dv_vectors_gpu.shape}")
        
        # Prepare document data for GPU
        print("--- Preparing document data for parallel processing ---")
        doc_word_indices = np.full((num_docs, max_words_per_doc), -1, dtype=np.int32)
        doc_word_counts = np.zeros(num_docs, dtype=np.int32)
        doc_meta_indices = np.full((num_docs, max_meta_items), -1, dtype=np.int32)
        doc_meta_counts = np.zeros(num_docs, dtype=np.int32)
        doc_tags = np.zeros(num_docs, dtype=np.int32)
        
        for i, doc in enumerate(corpus_list):
            word_indices = [self.wv.key_to_index.get(word) for word in doc.words]
            word_indices = [idx for idx in word_indices if idx is not None]
            
            # Flatten frequent itemsets into individual item indices
            meta_item_indices = []
            for itemset in doc.meta_words:  # Each itemset is a list of individual items
                for item in itemset:
                    item_idx = self.wv.key_to_index.get(item)  # Look up in word vocabulary
                    if item_idx is not None:
                        meta_item_indices.append(item_idx)
            
            # Limit meta item indices to prevent overflow
            if len(meta_item_indices) > max_meta_items:
                meta_item_indices = meta_item_indices[:max_meta_items]
            
            doc_word_counts[i] = len(word_indices)
            doc_meta_counts[i] = len(meta_item_indices)
            # Use index directly - dv.key_to_index is empty in gensim 4.x
            doc_tags[i] = i
            
            for j, idx in enumerate(word_indices):
                if j < max_words_per_doc:
                    doc_word_indices[i, j] = idx
                    
            for j, idx in enumerate(meta_item_indices):
                if j < max_meta_items:
                    doc_meta_indices[i, j] = idx
        
        # Move document data to GPU
        doc_word_indices_gpu = cp.asarray(doc_word_indices.flatten(), dtype=cp.int32)
        doc_word_counts_gpu = cp.asarray(doc_word_counts, dtype=cp.int32)
        doc_meta_indices_gpu = cp.asarray(doc_meta_indices.flatten(), dtype=cp.int32)
        doc_meta_counts_gpu = cp.asarray(doc_meta_counts, dtype=cp.int32)
        doc_tags_gpu = cp.asarray(doc_tags, dtype=cp.int32)
        
        print("--- Starting Optimized Parallel CUDA Training with Attention ---")

        for epoch in range(epochs_to_train):
            print(f"Epoch {epoch + 1}/{epochs_to_train}, Learning Rate: {alpha:.6f}")
            
            # Shuffle document order
            doc_order = list(range(num_docs))
            random.shuffle(doc_order)
            doc_order_gpu = cp.asarray(doc_order, dtype=cp.int32)
            
            # Pre-generate all negative samples
            vocab_size = len(self.wv.index_to_key)
            total_negative_samples = num_docs * max_words_per_doc * self.negative
            negative_samples = np.random.randint(0, vocab_size, total_negative_samples, dtype=np.int32)
            negative_samples_gpu = cp.asarray(negative_samples, dtype=np.int32)
            
            # Configure CUDA kernel launch parameters
            threads_per_block = 256
            blocks_per_grid = (num_docs + threads_per_block - 1) // threads_per_block
            
            # Launch parallel training kernel with attention
            doc_training_kernel(
                (blocks_per_grid,), (threads_per_block,),
                (wv_vectors_gpu, dv_vectors_gpu,
                doc_word_indices_gpu, doc_word_counts_gpu,
                doc_meta_indices_gpu, doc_meta_counts_gpu,
                doc_tags_gpu, negative_samples_gpu, doc_order_gpu,
                cp.float32(alpha), cp.int32(self.vector_size), cp.int32(self.negative),
                cp.int32(max_words_per_doc), cp.int32(max_meta_items), cp.int32(num_docs),
                cp.int32(len(self.wv.index_to_key)), cp.int32(len(self.dv.index_to_key)))
            )
            
            # Synchronize GPU
            cuda.Device().synchronize()
            
            # Check for kernel errors (vector size overflow)
            doc_tags_cpu = cp.asnumpy(doc_tags_gpu)
            if doc_tags_cpu[0] < -999998:
                raise RuntimeError(f"CUDA kernel failed: Vector size {self.vector_size} exceeded kernel limit of 512")
            
            if epochs_to_train > 1:
                alpha = max(min_alpha, alpha - (self.alpha - min_alpha) / (epochs_to_train - 1))

        # Move vectors back to CPU
        print("--- Moving vectors back to CPU ---")
        self.wv.vectors = cp.asnumpy(wv_vectors_gpu).reshape(self.wv.vectors.shape)
        self.dv.vectors = cp.asnumpy(dv_vectors_gpu).reshape(self.dv.vectors.shape)
        
        print("--- Optimized Parallel CUDA Training with Attention Finished ---")


# Backwards compatibility alias
Att2Freq = FIAT
