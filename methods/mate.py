import numpy as np
import cupy as cp # Use cupy for GPU acceleration
from cupy import cuda
from gensim.models.doc2vec import Doc2Vec
from gensim.models.keyedvectors import KeyedVectors
import random
from collections import Counter

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Custom CUDA kernel for parallel document processing
doc_training_kernel = cp.RawKernel(r'''
// Clamp gradient to prevent overflow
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
    
    // Use shuffled document order instead of sequential processing
    int doc_id = doc_order[thread_id];
    
    if (doc_id >= num_docs) return;
    
    int doc_start = doc_id * max_words_per_doc;
    int meta_start = doc_id * max_meta_per_doc;
    int word_count = doc_word_counts[doc_id];
    int meta_count = doc_meta_counts[doc_id];
    int doc_tag = doc_tags[doc_id];

    // Weights are now passed as parameters: w_dv, w_wv, w_meta

    // Bounds checking
    if (word_count <= 0 || doc_tag < 0 || doc_tag >= dv_size) return;
    
    // Process each word in the document
    for (int pos = 0; pos < word_count; pos++) {
        int word_idx = doc_word_indices[doc_start + pos];
        
        // Skip invalid word indices
        if (word_idx < 0 || word_idx >= vocab_size) continue;
        
        // Build context using proper weighted combination  
        float neu1[512]; // Increased limit for larger models
        if (vector_size > 512) {
            // This should never happen - fail loudly in kernel
            // Set a sentinel value that we can check on CPU side
            atomicAdd(&doc_tags[0], -999999);
            return;
        }
        
        for (int i = 0; i < vector_size; i++) neu1[i] = 0.0f;
        
        // Add document vector with fixed weight
        for (int i = 0; i < vector_size; i++) {
            neu1[i] += w_dv * dv_vectors[doc_tag * vector_size + i];
        }
        
        // Add average of context word vectors, scaled by fixed weight
        float word_sum[512];
        for (int i = 0; i < vector_size; i++) word_sum[i] = 0.0f;
        int valid_word_count = 0;
        
        for (int ctx = 0; ctx < word_count; ctx++) {
            if (ctx != pos) {
                int ctx_word_idx = doc_word_indices[doc_start + ctx];
                if (ctx_word_idx >= 0 && ctx_word_idx < vocab_size) {
                    for (int i = 0; i < vector_size; i++) {
                        word_sum[i] += wv_vectors[ctx_word_idx * vector_size + i];
                    }
                    valid_word_count++;
                }
            }
        }
        
        // Add averaged word vectors with fixed weight
        if (valid_word_count > 0) {
            for (int i = 0; i < vector_size; i++) {
                neu1[i] += w_wv * (word_sum[i] / (valid_word_count + 1e-10f));
            }
        }

        // Add average of metadata vectors, scaled by fixed weight
        if (meta_count > 0) {
            float meta_sum[512];
            for (int i = 0; i < vector_size; i++) meta_sum[i] = 0.0f;
            int valid_meta_count = 0;

            for (int m = 0; m < meta_count; m++) {
                int meta_idx = doc_meta_indices[meta_start + m];
                if (meta_idx >= 0 && meta_idx < meta_vocab_size) {
                    for (int i = 0; i < vector_size; i++) {
                        meta_sum[i] += meta_vectors[meta_idx * vector_size + i];
                    }
                    valid_meta_count++;
                }
            }

            // Add averaged metadata vectors with fixed weight
            if (valid_meta_count > 0) {
                for (int i = 0; i < vector_size; i++) {
                    neu1[i] += w_meta * (meta_sum[i] / (valid_meta_count + 1e-10f));
                }
            }
        }
        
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

        // Update context word vectors (scaled by their contribution weight)
        for (int ctx = 0; ctx < word_count; ctx++) {
            if (ctx != pos) {
                int ctx_word_idx = doc_word_indices[doc_start + ctx];
                if (ctx_word_idx >= 0 && ctx_word_idx < vocab_size) {
                    for (int i = 0; i < vector_size; i++) {
                        float grad_update = clamp_gradient(w_wv * neu1e[i], -0.1f, 0.1f);
                        atomicAdd(&wv_vectors[ctx_word_idx * vector_size + i], grad_update);
                    }
                }
            }
        }

        // Update metadata vectors (scaled by their contribution weight)
        if (meta_count > 0) {
            for (int m = 0; m < meta_count; m++) {
                int meta_idx = doc_meta_indices[meta_start + m];
                if (meta_idx >= 0 && meta_idx < meta_vocab_size) {
                    for (int i = 0; i < vector_size; i++) {
                        float grad_update = clamp_gradient(w_meta * neu1e[i], -0.1f, 0.1f);
                        atomicAdd(&meta_vectors[meta_idx * vector_size + i], grad_update);
                    }
                }
            }
        }
    }
}
''', 'train_doc_parallel')

class TaggedTransaction:
    """
    A data class for MATE transactions.

    Attributes:
        words: List of items in the transaction
        tags: Unique transaction ID(s)
        meta_words: List of metadata items (typically from frequent itemsets)
    """
    def __init__(self, words, tags, meta_words=None):
        self.words = words
        self.tags = tags
        self.meta_words = meta_words if meta_words is not None else []

class MATE(Doc2Vec):
    """
    MATE: Meta-Augmented Transaction Embedding

    An advanced Doc2Vec model that incorporates metadata (from frequent itemsets)
    for each document (transaction) to enhance transaction embeddings.

    It maintains three separate embedding matrices:
    - D (self.dv): For document/transaction IDs
    - W (self.wv): For main transaction items
    - C_W (self.meta_kv): For metadata items (from frequent itemsets)

    The contribution of each embedding type is controlled by weights:
    - w_dv: Weight for document vectors (default 0.1)
    - w_wv: Weight for word/item vectors (default 0.1)
    - w_meta: Weight for metadata vectors (default 0.8)
    """
    def __init__(self, w_dv=0.1, w_wv=0.1, w_meta=0.8, **kwargs):
        # Store embedding weights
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
        
        # ⭐️ THE FIX IS HERE: Manually build the vocabulary ⭐️
        
        # 1. Filter the word counts by min_count
        min_count = self.min_count if hasattr(self, 'min_count') else 1
        filtered_words = [word for word, count in meta_word_counts.items() if count >= min_count]
        
        # 2. Create the index-to-key list (the vocabulary)
        #    Sorting ensures the order is consistent every time.
        self.meta_kv.index_to_key = sorted(filtered_words)
        
        # 3. Create the key-to-index dictionary
        self.meta_kv.key_to_index = {word: i for i, word in enumerate(self.meta_kv.index_to_key)}

        print(f"Discovered {len(self.meta_kv.index_to_key)} unique metadata words.")
        
        # Manually initialize the vectors for the metadata vocab
        # Ensure vector_size is set correctly on the meta_kv object
        self.meta_kv.vector_size = self.vector_size
        self.meta_kv.vectors = np.random.uniform(
            -0.1, 0.1, (len(self.meta_kv.index_to_key), self.vector_size)
        ).astype(np.float32)

    def train(self, corpus_iterable, epochs=None):
        """
        Parallel CUDA training loop using custom kernel with synchronization.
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
        
        print("--- Starting Parallel CUDA Training with Metadata ---")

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
            negative_samples_gpu = cp.asarray(negative_samples, dtype=cp.int32)
            
            # Configure CUDA kernel launch parameters
            threads_per_block = 256
            blocks_per_grid = (num_docs + threads_per_block - 1) // threads_per_block
            
            # print(f"Launching kernel with {blocks_per_grid} blocks, {threads_per_block} threads per block")
            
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
        self.meta_kv.vectors = cp.asnumpy(meta_vectors_gpu).reshape(self.meta_kv.vectors.shape)
        
        print("--- Parallel CUDA Training Finished ---")


# Backwards compatibility alias
Meta2Vec = MATE