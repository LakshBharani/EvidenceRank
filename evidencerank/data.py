from __future__ import annotations
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    result = {str(record['_id']): record for record in records}
    if len(records) != len(result):
        raise ValueError('duplicate record ids')
    return result


def qrels(path):
    result = defaultdict(dict)
    with Path(path).open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            score = int(row['score'])
            if score > 0:
                result[str(row['query-id'])][str(row['corpus-id'])] = score
    return dict(result)


def load_dataset(path):
    path = Path(path)
    corpus = read_jsonl(path / 'corpus.jsonl')
    queries = read_jsonl(path / 'queries.jsonl')
    train, test = qrels(path / 'qrels/train.tsv'), qrels(path / 'qrels/test.tsv')
    if set(train) & set(test):
        raise ValueError('official train/test query IDs overlap')
    for judgments in (train, test):
        if not set(judgments) <= set(queries):
            raise ValueError('judged query is absent')
        if any(not set(docs) <= set(corpus) for docs in judgments.values()):
            raise ValueError('judged document is absent')
    return corpus, queries, train, test


def normalized_query(text):
    return ' '.join(tokenize(text))


def clean_training_ids(queries, train_ids, test_ids):
    test_texts = {normalized_query(queries[q]['text']) for q in test_ids}
    excluded = sorted(q for q in train_ids if normalized_query(queries[q]['text']) in test_texts)
    return sorted(set(train_ids) - set(excluded)), excluded


def canonical_training(queries, judgments, test_ids):
    eligible, excluded = clean_training_ids(queries, judgments, test_ids)
    grouped = defaultdict(list)
    for qid in eligible:
        grouped[normalized_query(queries[qid]['text'])].append(qid)
    merged, groups = {}, {}
    for identifiers in grouped.values():
        identifiers = sorted(identifiers)
        representative = identifiers[0]
        groups[representative] = identifiers
        labels = {}
        for qid in identifiers:
            for did, grade in judgments[qid].items():
                labels[did] = max(grade, labels.get(did, 0))
        merged[representative] = labels
    return merged, excluded, groups


def split_training(query_ids, seed=23):
    ordered = sorted(query_ids, key=lambda q: hashlib.sha256(f'{seed}:{q}'.encode()).hexdigest())
    if len(ordered) < 2:
        raise ValueError('at least two training queries required')
    n = max(1, round(len(ordered) * .1))
    return ordered[n:], ordered[:n]


def tokenize(text):
    return re.findall(r'[a-z0-9]+', text.lower())


class BM25:
    def __init__(self, corpus, k1=1.2, b=.75):
        self.ids = sorted(corpus)
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        lengths = []
        for i, identifier in enumerate(self.ids):
            doc = corpus[identifier]
            terms = tokenize(doc.get('title', '') + ' ' + doc['text'])
            counts = Counter(terms)
            lengths.append(len(terms))
            for term, count in counts.items():
                self.postings[term].append((i, count))
        self.lengths = np.asarray(lengths, dtype=np.float32)
        self.average = float(np.mean(self.lengths)) if lengths else 0
        if not self.ids or not self.average:
            raise ValueError('nonempty text corpus required')

    def search(self, query, k=20):
        if k < 1:
            raise ValueError('positive k required')
        scores = np.zeros(len(self.ids), dtype=np.float64)
        for term in set(tokenize(query)):
            posting = self.postings.get(term, [])
            if not posting:
                continue
            positions, counts = np.asarray(posting).T
            positions = positions.astype(np.int64)
            df = len(posting)
            idf = math.log(1 + (len(self.ids) - df + .5) / (df + .5))
            denom = counts + self.k1 * (1 - self.b + self.b * self.lengths[positions] / self.average)
            scores[positions] += idf * counts * (self.k1 + 1) / denom
        # Stable ordering makes score ties reproducible across machines.
        ranked = np.argsort(-scores, kind='stable')[:min(k, len(scores))]
        return [(self.ids[i], float(scores[i])) for i in ranked]


def training_pairs(query_ids, judgments, candidates, negatives=3):
    result = []
    for qid in query_ids:
        positives = set(judgments[qid])
        negative_ids = [did for did, _ in candidates[qid] if did not in positives][:negatives]
        if len(negative_ids) != negatives:
            raise ValueError('insufficient hard negatives after excluding all positives')
        result.extend((qid, did, 1.0) for did in sorted(positives))
        result.extend((qid, did, 0.0) for did in negative_ids)
    return result


def metrics(ranking, relevant, k=10):
    if k != 10 or not relevant or len(ranking) != len(set(ranking)):
        raise ValueError('cutoff k=10, relevance labels, and unique ranked IDs required')
    selected = ranking[:k]
    dcg = sum((2 ** relevant.get(did, 0) - 1) / math.log2(i + 2) for i, did in enumerate(selected))
    ideal = sum((2 ** grade - 1) / math.log2(i + 2) for i, grade in enumerate(sorted(relevant.values(), reverse=True)[:k]))
    rr = next((1 / (i + 1) for i, did in enumerate(selected) if did in relevant), 0.0)
    recall = len(set(selected) & set(relevant)) / len(relevant)
    return {'ndcg_at_10': dcg / ideal, 'mrr_at_10': rr, 'recall_at_10': recall}
