import numpy as np
import cupy as cp # Use cupy for GPU acceleration
from cupy import cuda
from gensim.models.doc2vec import Doc2Vec
from gensim.models.keyedvectors import KeyedVectors
import random
from collections import Counter

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Optimized CUDA kernel with O(N) complexity instead of O(N^2)
# Key optimizations:
# 1. Pre-compute word sum and meta sum ONCE before the position loop
# 2. For each position: context = (total_sum - current_word) / (count - 1)
# 3. Reduced register pressure by reusing buffers
doc_training_kernel = cp.RawKernel(r'''
__device__ float clamp_gradient(float value, float min_val, float max_val) {
    if (value < min_val) return min_val;
    if (value > max_val) return max_val;
    return value;
}

extern "C" __global__
void train_doc_parallel(
    float* wv_vectors, float* dv_vectors, float* meta_vectors,
    int* doc_word_indices, int* doc_word_counts,
    int* doc_meta_indices, int* doc_meta_counts,
    int* doc_tags, int* negative_samples_all, int* doc_order,
    float alpha, int vector_size, int negative_count,
    int max_words_per_doc, int max_meta_per_doc, int num_docs,
    int vocab_size, int dv_size, int meta_vocab_size,
    float w_dv, float w_wv, float w_meta
) {
    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_docs) return;

    int doc_id = doc_order[thread_id];
    if (doc_id >= num_docs) return;

    int doc_start = doc_id * max_words_per_doc;
    int meta_start = doc_id * max_meta_per_doc;
    int word_count = doc_word_counts[doc_id];
    int meta_count = doc_meta_counts[doc_id];
    int doc_tag = doc_tags[doc_id];

    if (word_count <= 1 || doc_tag < 0 || doc_tag >= dv_size) return;
    
    // Vector size check
    if (vector_size > 512) {
        atomicAdd(&doc_tags[0], -999999);
        return;
    }

    // =========================================================================
    // OPTIMIZATION 1: Pre-compute sums ONCE (hoisted out of position loop)
    // This reduces forward pass from O(N^2) to O(N)
    // =========================================================================
    
    // We reuse two buffers to reduce register pressure:
    // - cached_sum: used for meta sum, then word sum
    // - neu1: used for hidden layer computation
    float cached_sum[512];
    float neu1[512];
    float neu1e[512];
    
    // --- Pre-compute metadata sum (only once per document) ---
    float cached_meta_sum[512];
    for (int i = 0; i < vector_size; i++) cached_meta_sum[i] = 0.0f;
    int valid_meta_count = 0;
    
    if (meta_count > 0) {
        for (int m = 0; m < meta_count; m++) {
            int meta_idx = doc_meta_indices[meta_start + m];
            if (meta_idx >= 0 && meta_idx < meta_vocab_size) {
                for (int i = 0; i < vector_size; i++) {
                    cached_meta_sum[i] += meta_vectors[meta_idx * vector_size + i];
                }
                valid_meta_count++;
            }
        }
        // Pre-scale by weight and count
        if (valid_meta_count > 0) {
            float scale = w_meta / (float)valid_meta_count;
            for (int i = 0; i < vector_size; i++) {
                cached_meta_sum[i] *= scale;
            }
        }
    }
    
    // --- Pre-compute total word sum (only once per document) ---
    float cached_word_sum[512];
    for (int i = 0; i < vector_size; i++) cached_word_sum[i] = 0.0f;
    int valid_word_count = 0;
    
    for (int w = 0; w < word_count; w++) {
        int word_idx = doc_word_indices[doc_start + w];
        if (word_idx >= 0 && word_idx < vocab_size) {
            for (int i = 0; i < vector_size; i++) {
                cached_word_sum[i] += wv_vectors[word_idx * vector_size + i];
            }
            valid_word_count++;
        }
    }

    // =========================================================================
    // MAIN TRAINING LOOP - Now O(N) per position instead of O(N^2)
    // =========================================================================
    
    for (int pos = 0; pos < word_count; pos++) {
        int word_idx = doc_word_indices[doc_start + pos];
        if (word_idx < 0 || word_idx >= vocab_size) continue;

        // --- Build hidden layer (neu1) ---
        // neu1 = w_dv * doc_vec + w_wv * avg_context + w_meta * avg_meta
        
        float inv_ctx_count = (valid_word_count > 1) ? 1.0f / (float)(valid_word_count - 1) : 0.0f;
        
        for (int i = 0; i < vector_size; i++) {
            // Start with document vector
            float val = w_dv * dv_vectors[doc_tag * vector_size + i];
            
            // Add pre-computed metadata average (already scaled)
            if (valid_meta_count > 0) {
                val += cached_meta_sum[i];
            }
            
            // Add context words: (total_sum - current_word) / (count - 1)
            // This is the key O(N) optimization!
            if (valid_word_count > 1) {
                float current_word_val = wv_vectors[word_idx * vector_size + i];
                float context_sum = cached_word_sum[i] - current_word_val;
                val += w_wv * context_sum * inv_ctx_count;
            }
            
            neu1[i] = val;
        }

        // --- Initialize error vector ---
        for (int i = 0; i < vector_size; i++) neu1e[i] = 0.0f;

        // --- Positive sample (target word) ---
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

        // 2. Update metadata vectors
        if (valid_meta_count > 0) {
            float meta_scale = w_meta / (float)valid_meta_count;
            for (int m = 0; m < meta_count; m++) {
                int meta_idx = doc_meta_indices[meta_start + m];
                if (meta_idx >= 0 && meta_idx < meta_vocab_size) {
                    for (int i = 0; i < vector_size; i++) {
                        float update = clamp_gradient(meta_scale * neu1e[i], -0.1f, 0.1f);
                        atomicAdd(&meta_vectors[meta_idx * vector_size + i], update);
                    }
                }
            }
        }

        // 3. Update context word vectors
        // Note: This is still O(N) per position, but unavoidable for correct backprop
        // Total backprop is O(N^2), but forward pass is now O(N) which is the bigger win
        if (valid_word_count > 1) {
            float word_scale = w_wv * inv_ctx_count;
            for (int ctx = 0; ctx < word_count; ctx++) {
                if (ctx == pos) continue;
                int ctx_idx = doc_word_indices[doc_start + ctx];
                if (ctx_idx >= 0 && ctx_idx < vocab_size) {
                    for (int i = 0; i < vector_size; i++) {
                        float update = clamp_gradient(word_scale * neu1e[i], -0.1f, 0.1f);
                        atomicAdd(&wv_vectors[ctx_idx * vector_size + i], update);
                    }
                }
            }
        }
    }
}
''', 'train_doc_parallel')


class MATE(Doc2Vec):
    """
    Meta-Augmented Transaction Embedding (MATE)
    
    Optimized CUDA implementation with O(N) forward pass complexity.
    
    Extends Doc2Vec with a third embedding matrix for metadata (frequent itemsets).
    Hidden layer: h = w_dv * D + w_wv * avg(W_context) + w_meta * avg(M)
    """
    def __init__(self, w_dv=0.33, w_wv=0.33, w_meta=0.33, **kwargs):
        self.w_dv = w_dv
        self.w_wv = w_wv
        self.w_meta = w_meta

        # Initialize a new KeyedVectors instance for our metadata
        self.meta_kv = KeyedVectors(vector_size=kwargs.get('vector_size', 100))

        # We handle vocab building manually, so don't pass documents to parent
        kwargs.pop('documents', None)
        kwargs['dm'] = 1
        super().__init__(**kwargs)

    def build_vocab(self, corpus_iterable):
        """
        Builds three vocabularies: one for documents (tags), one for main words,
        and one for the new metadata words.
        """
        # First, build the document and main word vocabs using the parent method
        super().build_vocab(corpus_iterable)

        # Now, build the metadata vocabulary separately
        print("Building metadata vocabulary...")
        meta_word_counts = Counter()
        for transaction in corpus_iterable:
            meta_word_counts.update(transaction.meta_words)
        
        # Filter the word counts by min_count
        min_count = self.min_count if hasattr(self, 'min_count') else 1
        filtered_words = [word for word, count in meta_word_counts.items() if count >= min_count]
        
        # Create the index-to-key list (the vocabulary)
        self.meta_kv.index_to_key = sorted(filtered_words)
        
        # Create the key-to-index dictionary
        self.meta_kv.key_to_index = {word: i for i, word in enumerate(self.meta_kv.index_to_key)}

        print(f"Discovered {len(self.meta_kv.index_to_key)} unique metadata words.")
        
        # Manually initialize the vectors for the metadata vocab
        self.meta_kv.vector_size = self.vector_size
        self.meta_kv.vectors = np.random.uniform(
            -0.1, 0.1, (len(self.meta_kv.index_to_key), self.vector_size)
        ).astype(np.float32)

    def train(self, corpus_iterable, epochs=None):
        """
        Parallel CUDA training loop using optimized kernel.
        """
        epochs_to_train = epochs if epochs is not None else self.epochs
        alpha = self.alpha
        min_alpha = self.min_alpha
        
        corpus_list = list(corpus_iterable)
        num_docs = len(corpus_list)
        
        # Find max words per doc for memory allocation
        max_words_per_doc = max(len(doc.words) for doc in corpus_list)
        max_meta_per_doc = max(len(doc.meta_words) for doc in corpus_list) if corpus_list else 0
        
        print(f"Max words per doc: {max_words_per_doc}, Max meta per doc: {max_meta_per_doc}")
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
        meta_vectors_gpu = cp.asarray(self.meta_kv.vectors.flatten(), dtype=cp.float32)
        
        print(f"WV vectors shape: {self.wv.vectors.shape}, flattened: {wv_vectors_gpu.shape}")
        print(f"DV vectors shape: {self.dv.vectors.shape}, flattened: {dv_vectors_gpu.shape}")
        print(f"Meta vectors shape: {self.meta_kv.vectors.shape}, flattened: {meta_vectors_gpu.shape}")
        
        # Prepare document data for GPU
        print("--- Preparing document data for parallel processing ---")
        doc_word_indices = np.full((num_docs, max_words_per_doc), -1, dtype=np.int32)
        doc_word_counts = np.zeros(num_docs, dtype=np.int32)
        doc_meta_indices = np.full((num_docs, max_meta_per_doc), -1, dtype=np.int32)
        doc_meta_counts = np.zeros(num_docs, dtype=np.int32)
        doc_tags = np.zeros(num_docs, dtype=np.int32)
        
        for i, doc in enumerate(corpus_list):
            word_indices = [self.wv.key_to_index.get(word) for word in doc.words]
            word_indices = [idx for idx in word_indices if idx is not None]
            
            meta_indices = [self.meta_kv.key_to_index.get(mw) for mw in doc.meta_words]
            meta_indices = [idx for idx in meta_indices if idx is not None]
            
            doc_word_counts[i] = len(word_indices)
            doc_meta_counts[i] = len(meta_indices)
            # Use index directly - dv.key_to_index is empty in gensim 4.x
            doc_tags[i] = i
            
            for j, idx in enumerate(word_indices):
                if j < max_words_per_doc:
                    doc_word_indices[i, j] = idx
                    
            for j, idx in enumerate(meta_indices):
                if j < max_meta_per_doc:
                    doc_meta_indices[i, j] = idx
        
        # Move document data to GPU
        doc_word_indices_gpu = cp.asarray(doc_word_indices.flatten(), dtype=cp.int32)
        doc_word_counts_gpu = cp.asarray(doc_word_counts, dtype=cp.int32)
        doc_meta_indices_gpu = cp.asarray(doc_meta_indices.flatten(), dtype=cp.int32)
        doc_meta_counts_gpu = cp.asarray(doc_meta_counts, dtype=cp.int32)
        doc_tags_gpu = cp.asarray(doc_tags, dtype=cp.int32)
        
        print("--- Starting Optimized Parallel CUDA Training ---")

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
            negative_samples_gpu = cp.asarray(negative_samples, dtype=cp.int32)
            
            # Configure CUDA kernel launch parameters
            threads_per_block = 256
            blocks_per_grid = (num_docs + threads_per_block - 1) // threads_per_block
            
            # Launch parallel training kernel
            doc_training_kernel(
                (blocks_per_grid,), (threads_per_block,),
                (wv_vectors_gpu, dv_vectors_gpu, meta_vectors_gpu,
                doc_word_indices_gpu, doc_word_counts_gpu,
                doc_meta_indices_gpu, doc_meta_counts_gpu,
                doc_tags_gpu, negative_samples_gpu, doc_order_gpu,
                cp.float32(alpha), cp.int32(self.vector_size), cp.int32(self.negative),
                cp.int32(max_words_per_doc), cp.int32(max_meta_per_doc), cp.int32(num_docs),
                cp.int32(len(self.wv.index_to_key)), cp.int32(len(self.dv.index_to_key)),
                cp.int32(len(self.meta_kv.index_to_key)),
                cp.float32(self.w_dv), cp.float32(self.w_wv), cp.float32(self.w_meta))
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
        self.meta_kv.vectors = cp.asnumpy(meta_vectors_gpu).reshape(self.meta_kv.vectors.shape)
        
        print("--- Optimized Parallel CUDA Training Finished ---")


# Backwards compatibility alias
Meta2Vec = MATE
