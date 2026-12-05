from __future__ import annotations
import hashlib
import json
import platform
import importlib.metadata
import random
import time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from .data import BM25, canonical_training, load_dataset, metrics, sha256, split_training, training_pairs

MODEL = 'cross-encoder/ms-marco-TinyBERT-L2-v2'
MODEL_REVISION = '81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc'
CONFIG = {'seed': 23, 'epochs': 2, 'learning_rate': 2e-5, 'batch_size': 32,
          'max_length': 192, 'negatives_per_query': 3, 'candidate_k': 20, 'eval_k': 10,
          'checkpoint_selection': 'fixed final epoch; no test-based selection'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2)


def document(corpus, did):
    doc = corpus[did]
    return doc.get('title', '') + ' ' + doc['text']


def state_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def prepare(data_dir, run_dir):
    run = Path(run_dir)
    corpus, queries, train, test = load_dataset(data_dir)
    canonical, excluded, groups = canonical_training(queries, train, test)
    training, validation = split_training(canonical, CONFIG['seed'])
    bm25 = BM25(corpus)
    candidates = {qid: bm25.search(queries[qid]['text'], 50 if qid in train else CONFIG['candidate_k'])
                  for qid in sorted(set(train) | set(test))}
    files = ['corpus.jsonl', 'queries.jsonl', 'qrels/train.tsv', 'qrels/test.tsv']
    write_json(run / 'candidates.json', candidates)
    manifest = {'model': MODEL, 'model_revision': MODEL_REVISION, 'candidates_sha256': sha256(run / 'candidates.json'), 'config': CONFIG, 'data_sha256': {f: sha256(Path(data_dir) / f) for f in files},
                'corpus_documents': len(corpus), 'official_train_queries': len(train), 'official_test_queries': len(test),
                'excluded_duplicate_text_train_ids': excluded, 'canonical_training_queries': len(canonical),
                'training_text_groups': groups,
                'training_query_ids': training, 'validation_query_ids': validation, 'test_query_ids': sorted(test),
                'notes': 'BEIR public test query split; shared corpus; no claim about upstream pretraining contamination'}
    write_json(run / 'manifest.json', manifest)
    print(json.dumps({k: v for k, v in manifest.items() if not k.endswith('_ids')}, indent=2), flush=True)


def verify_run(data_dir, run_dir):
    run = Path(run_dir)
    manifest = json.loads((run / 'manifest.json').read_text())
    if manifest['config'] != CONFIG or manifest['model_revision'] != MODEL_REVISION:
        raise ValueError('frozen experiment configuration changed')
    for name, expected in manifest['data_sha256'].items():
        if sha256(Path(data_dir) / name) != expected:
            raise ValueError(f'dataset changed after prepare: {name}')
    if sha256(run / 'candidates.json') != manifest['candidates_sha256']:
        raise ValueError('candidate sets changed after prepare')
    return manifest


def load_model(path=MODEL):
    revision = MODEL_REVISION if str(path) == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(path, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(path, revision=revision, attn_implementation='eager')
    return tokenizer, model


def score_pairs(model, tokenizer, pairs, batch_size=32, device='cpu'):
    model.to(device).eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            encoded = tokenizer([p[0] for p in batch], [p[1] for p in batch], padding=True,
                                truncation=True, max_length=CONFIG['max_length'], return_tensors='pt').to(device)
            result.extend(model(**encoded).logits.flatten().detach().cpu().tolist())
    return result


def train(data_dir, run_dir, device='auto'):
    run = Path(run_dir)
    if (run / 'checkpoint').exists():
        raise ValueError('checkpoint already exists; use a fresh run directory')
    manifest = verify_run(data_dir, run)
    corpus, queries, original_judgments, test = load_dataset(data_dir)
    judgments, excluded, groups = canonical_training(queries, original_judgments, test)
    train_ids, val_ids = manifest['training_query_ids'], manifest['validation_query_ids']
    if set(train_ids) & (set(val_ids) | set(test)):
        raise ValueError('split overlap')
    if excluded != manifest['excluded_duplicate_text_train_ids'] or groups != manifest['training_text_groups'] or set(train_ids) | set(val_ids) != set(judgments):
        raise ValueError('training query text overlaps test or split changed')
    candidates = json.loads((run / 'candidates.json').read_text())
    pairs = training_pairs(train_ids, judgments, candidates, CONFIG['negatives_per_query'])
    random.seed(CONFIG['seed']); np.random.seed(CONFIG['seed']); torch.manual_seed(CONFIG['seed'])
    torch.set_num_threads(4)
    device = ('mps' if torch.backends.mps.is_available() else 'cpu') if device == 'auto' else device
    if device not in ('cpu', 'mps'):
        raise ValueError('use cpu or mps')
    tokenizer, model = load_model()
    initial_hash = state_hash(model)
    reference = {name: value.detach().cpu().clone() for name, value in model.named_parameters()}
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history = []
    started = time.perf_counter()
    rng = random.Random(CONFIG['seed'])
    for epoch in range(CONFIG['epochs']):
        shuffled = pairs.copy(); rng.shuffle(shuffled)
        model.train(); total = 0.0
        for step, start in enumerate(range(0, len(shuffled), CONFIG['batch_size'])):
            batch = shuffled[start:start + CONFIG['batch_size']]
            encoded = tokenizer([queries[q]['text'] for q, _, _ in batch],
                                [document(corpus, d) for _, d, _ in batch], padding=True, truncation=True,
                                max_length=CONFIG['max_length'], return_tensors='pt').to(device)
            labels = torch.tensor([label for _, _, label in batch], device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**encoded).logits.flatten()
            loss = loss_fn(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total += float(loss.detach().cpu()) * len(batch)
            if step % 25 == 0:
                print(f'epoch={epoch+1} step={step} loss={float(loss.detach().cpu()):.4f}', flush=True)
        average = total / len(shuffled)
        history.append({'epoch': epoch + 1, 'mean_training_bce': average})
        print(f'epoch={epoch+1} mean_bce={average:.6f}', flush=True)
    model.to('cpu')
    final_hash = state_hash(model)
    delta = sum(float(torch.sum((value.detach().cpu() - reference[name]) ** 2)) for name, value in model.named_parameters()) ** .5
    if initial_hash == final_hash or delta <= 0:
        raise RuntimeError('training did not change model parameters')
    model.save_pretrained(run / 'checkpoint'); tokenizer.save_pretrained(run / 'checkpoint')
    result = {'model': MODEL, 'model_revision': getattr(model.config, '_commit_hash', None),
              'parameter_count': sum(p.numel() for p in model.parameters()), 'training_pairs': len(pairs),
              'training_queries': len(train_ids), 'validation_queries': len(val_ids),
              'device': device, 'epochs': CONFIG['epochs'], 'history': history,
              'parameter_l2_delta': delta, 'initial_state_sha256': initial_hash, 'final_state_sha256': final_hash,
              'training_seconds': time.perf_counter()-started,
              'hardware': {'machine': platform.machine(), 'platform': platform.platform(), 'processor': platform.processor()},
              'versions': {'python': platform.python_version(), **{p: importlib.metadata.version(p) for p in ('torch','transformers','numpy','onnx','onnxruntime','safetensors')}},
              'checkpoint_policy': CONFIG['checkpoint_selection']}
    write_json(run / 'training.json', result)
    print(json.dumps(result, indent=2), flush=True)


def evaluate(data_dir, run_dir):
    run = Path(run_dir)
    if not (run / 'training.json').exists():
        raise ValueError('complete training before opening the test evaluation')
    corpus, queries, _, judgments = load_dataset(data_dir)
    manifest = verify_run(data_dir, run)
    training = json.loads((run / 'training.json').read_text())
    if set(manifest['test_query_ids']) != set(judgments):
        raise ValueError('test fixture changed')
    candidates = json.loads((run / 'candidates.json').read_text())
    qids = sorted(judgments)
    all_pairs, sizes = [], []
    for qid in qids:
        ids = [did for did, _ in candidates[qid]][:CONFIG['candidate_k']]
        sizes.append(len(ids))
        all_pairs.extend((queries[qid]['text'], document(corpus, did)) for did in ids)
    modes = {'bm25': None}
    torch.set_num_threads(4)
    for name, path in [('pretrained', MODEL), ('finetuned', str(run / 'checkpoint'))]:
        tokenizer, model = load_model(path)
        expected = training['initial_state_sha256' if name == 'pretrained' else 'final_state_sha256']
        if state_hash(model) != expected:
            raise ValueError(f'{name} model differs from recorded training state')
        started = time.perf_counter()
        scores = score_pairs(model, tokenizer, all_pairs)
        modes[name] = {'scores': scores, 'scoring_seconds': time.perf_counter() - started}
    report = {'test_queries': len(qids), 'candidate_k': CONFIG['candidate_k'], 'eval_k': CONFIG['eval_k'],
              'candidate_ceiling_recall_at_20': float(np.mean([len(set(d for d, _ in candidates[q][:20]) & set(judgments[q])) / len(judgments[q]) for q in qids])),
              'manifest_sha256': sha256(run / 'manifest.json'), 'modes': {},
              'notes': 'public BEIR SciFact test queries; no test-time tuning; same BM25 candidate sets'}
    for name, mode in modes.items():
        per_query, offset = [], 0
        for qid, size in zip(qids, sizes):
            ids = [did for did, _ in candidates[qid]][:size]
            if mode is not None:
                scores = mode['scores'][offset:offset + size]
                ids = [did for _, did in sorted(zip(scores, ids), key=lambda x: -x[0])]
            offset += size
            per_query.append({'query_id': qid, **metrics(ids, judgments[qid], CONFIG['eval_k']), 'ranking': ids})
        report['modes'][name] = {key: float(np.mean([r[key] for r in per_query])) for key in ('ndcg_at_10', 'mrr_at_10', 'recall_at_10')}
        report['modes'][name]['cases'] = per_query
        if mode is not None:
            report['modes'][name]['scoring_seconds'] = mode['scoring_seconds']
    write_json(run / 'evaluation.json', report)
    print(json.dumps({**report, 'modes': {n: {k: v for k, v in m.items() if k != 'cases'} for n, m in report['modes'].items()}}, indent=2), flush=True)
