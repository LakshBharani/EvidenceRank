# Explain the experiment

**What changes during training?** All 4,386,049 parameters of a two-layer TinyBERT cross-encoder are updated by AdamW using binary cross-entropy on SciFact query/document relevance pairs. The artifact records initial/final tensor hashes, parameter L2 movement, loss by epoch and package versions. This is supervised parameter training, not a prompt or a pretrained-model wrapper.

**Why cross-encoder after BM25?** BM25 retrieves 20 documents from the full 5,183-document corpus. A cross-encoder attends jointly over query and document tokens, which can improve relevance at higher compute cost. A bi-encoder embeds them separately and supports cheaper vector retrieval. The reranker cannot recover a relevant document absent from its 20 candidates; candidate recall makes that ceiling visible.

**Where do labels and negatives come from?** Positive judgments come only from official training qrels. Three hard negatives come from BM25 results after excluding every known positive. Training examples without a positive judgment are treated as negative, so incomplete annotation remains a limitation. Duplicate normalized training claims are merged and their positives unioned before negative mining.

**What prevents leakage?** Official query IDs are separated. Two training texts also present in public test queries are removed using text only, and remaining duplicate training texts are merged before splitting 725 training/80 reserved validation queries. No test labels select examples, checkpoints or hyperparameters. The final epoch after two fixed epochs is always used. Corpus documents are shared across splits, and upstream pretrained-model exposure to public SciFact cannot be ruled out.

**Why keep validation unused?** This is a deliberately fixed-budget comparison, not a hyperparameter search. Reserved validation text supplies an independent inference timing workload. It does not choose the final checkpoint.

**What does int8 mean here?** ONNX Runtime dynamically quantizes supported MatMul activations and stores quantized MatMul/Gather weights. Quantizing Gather matters because this model's embedding table dominates its size. It is not quantization-aware training. Compare actual exported bytes, full-test ranking quality and warmed CPU latency: a smaller model need not be faster at this size and batch.

**What is measured?** nDCG@10 rewards relevant documents near the top, MRR@10 focuses on the first relevant result, and Recall@10 measures coverage. All methods rank the same 20 retrieved documents for all 300 public test queries. Latency is inference-only, batch 8, four CPU threads, five warmups and 40 timed repetitions; retrieval, tokenization, network and cold start are excluded.

**What would change in production?** Use a task-specific private evaluation set, audit incomplete/contradictory labels, evaluate long-document chunking beyond 192 tokens, monitor relevance and latency drift, and measure full-request p95 under concurrent traffic. This repository is a scientific evidence retrieval experiment, not a clinical tool or a production-scale serving claim.
