from __future__ import annotations
import json
import platform
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from .data import load_dataset, metrics, sha256
from .pipeline import CONFIG, document, load_model, score_pairs, state_hash, verify_run, write_json


def session(path):
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    settings.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=settings, providers=['CPUExecutionProvider'])


def inputs(tokenizer, pairs):
    encoded = tokenizer([p[0] for p in pairs], [p[1] for p in pairs], padding=True, truncation=True,
                        max_length=CONFIG['max_length'], return_tensors='np')
    return {key: np.asarray(value, dtype=np.int64) for key, value in encoded.items()}


def ort_scores(runtime, tokenizer, pairs, batch_size=32):
    names = {item.name for item in runtime.get_inputs()}
    result = []
    for start in range(0, len(pairs), batch_size):
        feed = inputs(tokenizer, pairs[start:start+batch_size])
        result.extend(runtime.run(None, {k:v for k,v in feed.items() if k in names})[0].reshape(-1).tolist())
    return result


def export(data_dir, run_dir):
    run = Path(run_dir)
    verify_run(data_dir, run)
    training = json.loads((run / 'training.json').read_text())
    tokenizer, model = load_model(str(run / 'checkpoint'))
    if state_hash(model) != training['final_state_sha256']:
        raise ValueError('checkpoint differs from trained state')
    model.eval()
    folder = run / 'onnx'
    folder.mkdir(exist_ok=False)
    pair = [('Which evidence supports this claim?', 'A scientific abstract supplies relevant supporting evidence.')]
    feed = tokenizer([pair[0][0]], [pair[0][1]], return_tensors='pt')
    names = ['input_ids', 'attention_mask', 'token_type_ids']
    class Logits(torch.nn.Module):
        def __init__(self, model):
            super().__init__(); self.model = model
        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
    fp32, int8 = folder / 'model-fp32.onnx', folder / 'model-int8.onnx'
    with torch.no_grad():
        torch.onnx.export(Logits(model), tuple(feed[name] for name in names), str(fp32), input_names=names,
                          output_names=['logits'], dynamic_axes={**{n:{0:'batch',1:'sequence'} for n in names},'logits':{0:'batch'}},
                          opset_version=17, dynamo=False, external_data=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=['MatMul', 'Gather'])
    check = pair + [('Does exercise affect sleep?', 'This paper studies kidney transplant outcomes.')]
    pt = np.asarray(score_pairs(model, tokenizer, check))
    floating = np.asarray(ort_scores(session(fp32), tokenizer, check))
    quantized = np.asarray(ort_scores(session(int8), tokenizer, check))
    fp_error = float(np.max(np.abs(pt-floating)))
    if not np.all(np.isfinite(quantized)) or fp_error > 1e-3:
        raise RuntimeError('export numerical parity failed')
    report = {'fp32_bytes': fp32.stat().st_size, 'int8_bytes': int8.stat().st_size,
              'size_reduction_fraction': 1-int8.stat().st_size/fp32.stat().st_size,
              'fp32_sha256': sha256(fp32), 'int8_sha256': sha256(int8),
              'pytorch_vs_onnx_max_abs_logit_error': fp_error,
              'fp32_vs_int8_smoke_max_abs_logit_error': float(np.max(np.abs(floating-quantized))),
              'quantized_ops': ['MatMul','Gather'], 'provider':'CPUExecutionProvider',
              'notes':'int8 weight storage with dynamic activation quantization for supported MatMul; CPU only'}
    write_json(run / 'export.json', report)
    print(json.dumps(report, indent=2), flush=True)


def benchmark(data_dir, run_dir):
    run = Path(run_dir)
    manifest = verify_run(data_dir, run)
    export_report = json.loads((run / 'export.json').read_text())
    paths = {name: run / 'onnx' / f'model-{name}.onnx' for name in ('fp32','int8')}
    for name,path in paths.items():
        if sha256(path) != export_report[f'{name}_sha256']:
            raise ValueError('exported model changed')
    corpus, queries, _, judgments = load_dataset(data_dir)
    candidates = json.loads((run / 'candidates.json').read_text())
    tokenizer, _ = load_model(str(run / 'checkpoint'))
    qids = sorted(judgments)
    pairs = [(queries[q]['text'],document(corpus,d)) for q in qids for d,_ in candidates[q][:CONFIG['candidate_k']]]
    report = {'candidate_k':CONFIG['candidate_k'],'test_queries':len(qids),'provider':'CPUExecutionProvider',
              'threads':4,'hardware':platform.machine(),'warmup_runs':5,'timed_runs':40,'batch_size':8,
              'latency_scope':'model inference only, tokenization and candidate retrieval excluded; warmed CPU batches',
              'modes':{}}
    # Latency uses validation text, never evaluation labels or quality-based selection.
    val_qid = manifest['validation_query_ids'][0]
    timing_pairs = [(queries[val_qid]['text'],document(corpus,d)) for d,_ in candidates[val_qid][:8]]
    all_scores = {}
    for name,path in paths.items():
        runtime = session(path)
        scores = ort_scores(runtime,tokenizer,pairs)
        all_scores[name] = np.asarray(scores)
        cases=[]; offset=0
        for q in qids:
            ids=[did for did,_ in candidates[q][:CONFIG['candidate_k']]]
            row=scores[offset:offset+len(ids)];offset+=len(ids)
            ranking=[did for _,did in sorted(zip(row,ids),key=lambda x:-x[0])]
            cases.append({'query_id':q,**metrics(ranking,judgments[q]),'ranking':ranking})
        names={i.name for i in runtime.get_inputs()}
        feed={k:v for k,v in inputs(tokenizer,timing_pairs).items() if k in names}
        for _ in range(report['warmup_runs']):runtime.run(None,feed)
        timings=[]
        for _ in range(report['timed_runs']):
            start=time.perf_counter();runtime.run(None,feed);timings.append((time.perf_counter()-start)*1000)
        report['modes'][name]={key:float(np.mean([r[key] for r in cases])) for key in ('ndcg_at_10','mrr_at_10','recall_at_10')}
        report['modes'][name].update({'batch_latency_ms_p50':float(np.percentile(timings,50)),
                                    'batch_latency_ms_p95':float(np.percentile(timings,95)),
                                    'cases':cases})
    differences = np.abs(all_scores['fp32'] - all_scores['int8'])
    report['full_test_logit_comparison'] = {'pairs':len(pairs),'max_abs_error':float(differences.max()), 'mean_abs_error':float(differences.mean())}
    fp_cases = report['modes']['fp32']['cases']
    int_cases = report['modes']['int8']['cases']
    report['mean_top10_set_overlap_fraction'] = float(np.mean([len(set(a['ranking'][:10]) & set(b['ranking'][:10]))/10 for a,b in zip(fp_cases,int_cases)]))
    write_json(run/'deployment.json',report)
    print(json.dumps({**report,'modes':{n:{k:v for k,v in m.items() if k!='cases'} for n,m in report['modes'].items()}},indent=2),flush=True)
