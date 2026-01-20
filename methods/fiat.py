import numpy as np
import cupy as cp # Use cupy for GPU acceleration
from cupy import cuda
from gensim.models.doc2vec import Doc2Vec
from gensim.models.keyedvectors import KeyedVectors
import random
from collections import Counter

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Custom CUDA kernel for parallel document processing with attention mechanism
doc_training_kernel = cp.RawKernel(r'''
// Clamp gradient to prevent overflow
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
    
    // Use shuffled document order instead of sequential processing
    int doc_id = doc_order[thread_id];
    
    if (doc_id >= num_docs) return;
    
    int doc_start = doc_id * max_words_per_doc;
    int meta_start = doc_id * max_meta_items;
    int word_count = doc_word_counts[doc_id];
    int meta_item_count = doc_meta_counts[doc_id];  // Total individual items from frequent itemsets
    int doc_tag = doc_tags[doc_id];
    
    // Bounds checking
    if (word_count <= 0 || doc_tag < 0 || doc_tag >= dv_size) return;
    
    // Process each word in the document
    for (int pos = 0; pos < word_count; pos++) {
        int word_idx = doc_word_indices[doc_start + pos];
        
        // Skip invalid word indices
        if (word_idx < 0 || word_idx >= vocab_size) continue;
        
        // Build context using attention-weighted combination  
        float neu1[512]; // Increased limit for larger models
        if (vector_size > 512) {
            // This should never happen - fail loudly in kernel
            // Set a sentinel value that we can check on CPU side
            atomicAdd(&doc_tags[0], -999999);
            return;
        }
        
        for (int i = 0; i < vector_size; i++) neu1[i] = 0.0f;
        
        // Fixed weights for document and word matrices only
        float w_dv = 0.2f; // Document vector weight
        float w_wv = 0.8f; // Word vectors weight
        
        // Add document vector with computed weight
        for (int i = 0; i < vector_size; i++) {
            neu1[i] += w_dv * dv_vectors[doc_tag * vector_size + i];
        }
        
        // COMPUTE ATTENTION WEIGHTS ONCE AND STORE FOR REUSE
        float word_attention_weights[128]; // Store attention weights for reuse
        int ctx_indices[128]; // Store context word indices for reuse
        int valid_ctx_count = 0;
        bool use_attention = (meta_item_count > 0 && word_count > 1);
        
        if (use_attention) {
            // Single computation of attention weights - will be reused for gradients
            int actual_word_count = word_count > 128 ? 128 : word_count;
            
            for (int i = 0; i < actual_word_count; i++) word_attention_weights[i] = 0.0f;
            
            // Collect valid context word indices and compute attention
            for (int ctx = 0; ctx < word_count && valid_ctx_count < 128; ctx++) {
                if (ctx != pos) {
                    int ctx_word_idx = doc_word_indices[doc_start + ctx];
                    if (ctx_word_idx >= 0 && ctx_word_idx < vocab_size) {
                        ctx_indices[valid_ctx_count] = ctx_word_idx;
                        
                        // Compute attention score using individual items from frequent itemsets
                        float ctx_attention = 0.0f;
                        int actual_meta_items = meta_item_count > 128 ? 128 : meta_item_count;
                        
                        for (int m = 0; m < actual_meta_items; m++) {
                            int meta_item_idx = doc_meta_indices[meta_start + m];
                            if (meta_item_idx >= 0 && meta_item_idx < vocab_size) {
                                // Attention score = similarity between context word and frequent item (both from word matrix)
                                float similarity = 0.0f;
                                for (int d = 0; d < vector_size; d++) {
                                    similarity += wv_vectors[ctx_word_idx * vector_size + d] * 
                                                 wv_vectors[meta_item_idx * vector_size + d];
                                }
                                ctx_attention += similarity;
                            }
                        }
                        
                        word_attention_weights[valid_ctx_count] = ctx_attention;
                        valid_ctx_count++;
                    }
                }
            }
            
            // Softmax normalization of attention weights
            if (valid_ctx_count > 0) {
                float max_attention = -1e9f;
                for (int i = 0; i < valid_ctx_count; i++) {
                    if (word_attention_weights[i] > max_attention) {
                        max_attention = word_attention_weights[i];
                    }
                }
                
                float attention_sum = 0.0f;
                for (int i = 0; i < valid_ctx_count; i++) {
                    word_attention_weights[i] = expf(word_attention_weights[i] - max_attention);
                    attention_sum += word_attention_weights[i];
                }
                
                if (attention_sum > 1e-8f) {
                    for (int i = 0; i < valid_ctx_count; i++) {
                        word_attention_weights[i] /= (attention_sum + 1e-10f);
                    }
                    
                    // Apply attention-weighted sum of context words
                    for (int i = 0; i < valid_ctx_count; i++) {
                        int ctx_word_idx = ctx_indices[i];
                        for (int d = 0; d < vector_size; d++) {
                            neu1[d] += w_wv * word_attention_weights[i] * wv_vectors[ctx_word_idx * vector_size + d];
                        }
                    }
                }
            }
        } else {
            // Fallback: simple average when no meta vectors available
            float word_sum[512];
            for (int i = 0; i < vector_size; i++) word_sum[i] = 0.0f;
            int valid_word_count = 0;
            
            for (int ctx = 0; ctx < word_count; ctx++) {
                if (ctx != pos) {
                    int ctx_word_idx = doc_word_indices[doc_start + ctx];
                    if (ctx_word_idx >= 0 && ctx_word_idx < vocab_size) {
                        ctx_indices[valid_word_count] = ctx_word_idx; // Store for gradient reuse
                        for (int i = 0; i < vector_size; i++) {
                            word_sum[i] += wv_vectors[ctx_word_idx * vector_size + i];
                        }
                        valid_word_count++;
                    }
                }
            }
            
            valid_ctx_count = valid_word_count; // Set for gradient reuse
            if (valid_word_count > 0) {
                for (int i = 0; i < vector_size; i++) {
                    neu1[i] += w_wv * (word_sum[i] / (valid_word_count + 1e-10f));
                }
            }
        }
        
        // Note: Meta vectors are used only for attention weights, not directly added to context
        
        // Negative sampling and gradient computation
        float neu1e[512];
        for (int i = 0; i < vector_size; i++) neu1e[i] = 0.0f;
        
        // Process target word (positive sample)
        float dot = 0.0f;
        for (int i = 0; i < vector_size; i++) {
            dot += neu1[i] * wv_vectors[word_idx * vector_size + i];
        }
        float f = 1.0f / (1.0f + expf(-dot));
        float gradient = (1.0f - f) * alpha;
        
        // Accumulate gradient for context vectors, don't update target word
        for (int i = 0; i < vector_size; i++) {
            neu1e[i] += gradient * wv_vectors[word_idx * vector_size + i];
            // Note: Target word vector is NOT updated here - only context gets updated
        }
        
        // Process negative samples
        // Use thread_id instead of doc_id for consistent negative sample indexing
        int neg_start = (thread_id * max_words_per_doc + pos) * negative_count;
        for (int neg = 0; neg < negative_count; neg++) {
            int neg_word_idx = negative_samples_all[neg_start + neg];
            
            // Bounds check for negative sample
            if (neg_word_idx < 0 || neg_word_idx >= vocab_size) continue;
            
            dot = 0.0f;
            for (int i = 0; i < vector_size; i++) {
                dot += neu1[i] * wv_vectors[neg_word_idx * vector_size + i];
            }
            f = 1.0f / (1.0f + expf(-dot));
            gradient = (0.0f - f) * alpha;
            
            for (int i = 0; i < vector_size; i++) {
                neu1e[i] += gradient * wv_vectors[neg_word_idx * vector_size + i];
                float grad_update = clamp_gradient(gradient * neu1[i], -0.1f, 0.1f);
                atomicAdd(&wv_vectors[neg_word_idx * vector_size + i], grad_update);
            }
        }

        // Scale gradients by weights used in context building
        // Update document vector (scaled by its contribution weight)
        for (int i = 0; i < vector_size; i++) {
            float grad_update = clamp_gradient(w_dv * neu1e[i], -0.1f, 0.1f);
            atomicAdd(&dv_vectors[doc_tag * vector_size + i], grad_update);
        }

        // REUSE PRE-COMPUTED ATTENTION WEIGHTS FOR GRADIENT UPDATES
        if (use_attention && valid_ctx_count > 0) {
            // Apply attention-weighted gradients using pre-computed weights
            for (int i = 0; i < valid_ctx_count; i++) {
                int ctx_word_idx = ctx_indices[i];
                for (int d = 0; d < vector_size; d++) {
                    float grad_update = clamp_gradient(w_wv * word_attention_weights[i] * neu1e[d], -0.1f, 0.1f);
                    atomicAdd(&wv_vectors[ctx_word_idx * vector_size + d], grad_update);
                }
            }
        } else if (valid_ctx_count > 0) {
            // Fallback: uniform gradient update using stored indices
            float uniform_weight = 1.0f / (valid_ctx_count + 1e-10f);
            for (int i = 0; i < valid_ctx_count; i++) {
                int ctx_word_idx = ctx_indices[i];
                for (int d = 0; d < vector_size; d++) {
                    float grad_update = clamp_gradient(w_wv * uniform_weight * neu1e[d], -0.1f, 0.1f);
                    atomicAdd(&wv_vectors[ctx_word_idx * vector_size + d], grad_update);
                }
            }
        }
        
        // Meta vectors are updated indirectly through their influence on word attention
        // No direct gradient updates to meta vectors to keep them as attention guides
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
        Parallel CUDA training loop using custom kernel with attention mechanism.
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
        
        print("--- Starting Parallel CUDA Training with Metadata Attention ---")

        for epoch in range(epochs_to_train):
            print(f"Epoch {epoch + 1}/{epochs_to_train}, Learning Rate: {alpha:.6f}")
            
            # Shuffle document order
            doc_order = list(range(num_docs))
            random.shuffle(doc_order)
            doc_order_gpu = cp.asarray(doc_order, dtype=cp.int32)
            
            # Pre-generate all negative samples
            # print("Generating negative samples...")
            vocab_size = len(self.wv.index_to_key)
            total_negative_samples = num_docs * max_words_per_doc * self.negative
            negative_samples = np.random.randint(0, vocab_size, total_negative_samples, dtype=np.int32)
            negative_samples_gpu = cp.asarray(negative_samples, dtype=np.int32)
            
            # Configure CUDA kernel launch parameters
            threads_per_block = 256
            blocks_per_grid = (num_docs + threads_per_block - 1) // threads_per_block
            
            # print(f"Launching kernel with {blocks_per_grid} blocks, {threads_per_block} threads per block")
            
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
            
            # Synchronize GPU - this is the "wait" you asked about!
            cuda.Device().synchronize()
            
            # Check for kernel errors (vector size overflow)
            doc_tags_cpu = cp.asnumpy(doc_tags_gpu)
            if doc_tags_cpu[0] < -999998:  # Check for sentinel value
                raise RuntimeError(f"CUDA kernel failed: Vector size {self.vector_size} exceeded kernel limit of 512")
            
            # print("GPU synchronization complete")
            
            if epochs_to_train > 1:
                alpha = max(min_alpha, alpha - (self.alpha - min_alpha) / (epochs_to_train - 1))

        # Move vectors back to CPU
        print("--- Moving vectors back to CPU ---")
        self.wv.vectors = cp.asnumpy(wv_vectors_gpu).reshape(self.wv.vectors.shape)
        self.dv.vectors = cp.asnumpy(dv_vectors_gpu).reshape(self.dv.vectors.shape)
        
        print("--- Parallel CUDA Training with Attention Finished ---")


# Backwards compatibility alias
Att2Freq = FIAT