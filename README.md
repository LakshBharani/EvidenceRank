# EvidenceRank

Train a compact scientific-evidence cross-encoder, measure it against lexical retrieval and its pretrained starting point, then export and evaluate its own quantized CPU model. The experiment includes actual supervised parameter updates and a reproducible public benchmark.

## Measured results

One fixed two-epoch run on BEIR SciFact; all 300 public test queries use the same 20 BM25 candidates retrieved from 5,183 documents.

| Method | nDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| BM25 |0.6605|0.6270|0.7876|
| Pretrained TinyBERT cross-encoder |0.6309|0.5998|0.7548|
| Fine-tuned TinyBERT cross-encoder |0.6467|0.6173|0.7631|
| Fine-tuned ONNX int8 |0.6491|0.6209|0.7631|

Fine-tuning improves nDCG@10 by 2.50% relative to the pretrained starting point, but **BM25 remains stronger**. This result does not justify deploying the reranker for relevance alone. Candidate Recall@20 is 0.8292, so downstream reranking cannot recover the remaining relevant documents.

The 4,386,049-parameter model is trained on 2,989 labeled pairs from 725 training queries; 80 queries remain reserved. Training BCE falls from 0.8993 to 0.5712. Initial/final state hashes differ and measured parameter L2 movement is 0.7105. The training uses three BM25 hard negatives per query, excludes all known positives and applies AdamW at 2e-5. It updates model weights rather than adding prompts.

The trained model exports to ONNX FP32 (17,586,275 bytes) and dynamic int8 (4,486,710 bytes): **74.49% smaller**. PyTorch/FP32 ONNX smoke parity has maximum absolute logit error 5.63e-6. On the fixed batch, FP32/int8 CPU p50 is 6.233/3.950 ms (36.6% lower); p95 is 7.903/4.072 ms. Int8 nDCG@10 is 0.6491, and average top 10 set overlap with FP32 is 97.77%. Full int8 quality and warmed CPU timing are in [sample-results/deployment.json](sample-results/deployment.json). Timing uses a single fixed batch of 8 validation pairs, five warmups and 40 repetitions with four CPU threads. It excludes retrieval, tokenization and cold start; its p95 is not a service-level p95.

## Run

Python 3.12 was used. Use a virtual environment and keep data/checkpoints outside the checkout. The tested package versions are recorded in [sample-results/training.json](sample-results/training.json); platform differences can change floating-point results and latency.

```bash
python3 -m venv ../evidencerank-venv
source ../evidencerank-venv/bin/activate
pip install -r requirements-tested.txt
pip install -e .
mkdir -p ../evidencerank-data
curl -L https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip -o ../evidencerank-data/scifact.zip
unzip ../evidencerank-data/scifact.zip -d ../evidencerank-data
export HF_HOME="$(pwd)/../evidencerank-data/hf-cache"
python -m evidencerank prepare ../evidencerank-data/scifact ../evidencerank-data/my-run
python -m evidencerank train ../evidencerank-data/scifact ../evidencerank-data/my-run --device auto
python -m evidencerank evaluate ../evidencerank-data/scifact ../evidencerank-data/my-run
python -m evidencerank export ../evidencerank-data/scifact ../evidencerank-data/my-run
python -m evidencerank benchmark ../evidencerank-data/scifact ../evidencerank-data/my-run
python -m unittest discover -s tests -v
```

`--device auto` uses Apple MPS when available, otherwise CPU. CUDA training and GPU serving have not been implemented or benchmarked. Downloads and package installation require internet; later stages can use the cached model. The model revision is pinned to 81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc. Output stages refuse to overwrite existing reports; use a fresh run directory for a new experiment.

## Experiment integrity

The official 809 training/300 test query IDs are preserved in the manifest. Two training claims duplicate normalized test-query texts and are excluded without consulting test labels. Two other duplicate training-text groups are merged, unioning all positive judgments before negative mining. The remaining 805 canonical claims are split deterministically into 725 training and 80 reserved validation queries.

Hyperparameters and final-epoch checkpoint selection are fixed before observing test scores. Validation does not select a checkpoint. Dataset file hashes and candidate hashes are checked before training, evaluation, export and benchmarking. Evaluation verifies the pretrained model is the actual starting state and the trained model is the recorded final state. The benchmark ranks identical candidate IDs for each method. Tests exercise graded nDCG, missing-gold recall denominators, positive exclusion, duplicate-text handling, split separation, stable retrieval ties and frozen-input tampering.

The reported run is `run-v4`. Earlier development runs trained weights while the independent audit found split hygiene issues; they were not evaluated on test relevance. The final run excludes these overlaps before training. Models and dataset contents are not committed. Reports contain query/document identifiers, rankings and aggregate metrics. Floating score accumulation can differ at machine precision across processes while ranked candidates remain stable on this fixture; bitwise cross-device training reproducibility is not claimed.

This is **BEIR's public test split**, not the original hidden SciFact test. Corpus documents are shared between query splits. Upstream model pretraining exposure to this public corpus cannot be ruled out. There is no private-data, unseen-document, production-scale, or clinical-performance claim. See [INTERVIEW.md](INTERVIEW.md) for design tradeoffs.

## Sources and licenses

- [BEIR dataset collection](https://github.com/beir-cellar/beir): official SciFact archive and evaluation context.
- [SciFact](https://github.com/allenai/scifact) and its [current license](https://github.com/allenai/scifact/blob/master/LICENSE): claims and annotations CC BY 4.0; abstract corpus ODC-By 1.0. Download from upstream; retain its attribution and license terms. The archive's SHA256 is recorded in [sample-results/sources.json](sample-results/sources.json).
- [TinyBERT cross-encoder](https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2): Apache 2.0 pretrained weights, pinned revision above. Model license remains separate from this repository's MIT code license.
- [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html): dynamic int8 MatMul/Gather weight quantization, CPUExecutionProvider.
