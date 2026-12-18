"""Train and evaluate four-genre models on work-disjoint Wikisource excerpts."""
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
LABELS = ['校园', '悬疑', '科幻', '仙侠']


def load_splits():
    train = json.loads((DATA / 'genre_novels_train.json').read_text(encoding='utf-8'))
    test = json.loads((DATA / 'genre_novels_test.json').read_text(encoding='utf-8'))
    if not train or not test:
        raise ValueError('Both genre corpus splits must be non-empty.')
    for rows in (train, test):
        for row in rows:
            if not row.get('text', '').strip() or row.get('label') not in LABELS or not row.get('work_id'):
                raise ValueError('Every excerpt needs text, one of the four labels, and work_id.')
    train_works = {r['work_id'] for r in train if not r['work_id'].startswith('demo-original-')}
    test_works = {r['work_id'] for r in test}
    if train_works & test_works:
        raise ValueError(f'Work leakage detected: {sorted(train_works & test_works)}')
    if {r['label'] for r in train} != set(LABELS) or {r['label'] for r in test} != set(LABELS):
        raise ValueError('Every split must contain all four labels.')
    return train, test


def aggregate_by_work(rows, predicted, probabilities=None):
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        grouped[row['work_id']].append(i)
    result = {}
    for work_id, indices in grouped.items():
        votes = Counter(predicted[i] for i in indices)
        if probabilities is None:
            label = max(LABELS, key=lambda value: (votes[value], -LABELS.index(value)))
        else:
            mean_probs = [sum(probabilities[i][j] for i in indices) / len(indices) for j in range(len(LABELS))]
            label = max(range(len(LABELS)), key=lambda j: (votes[LABELS[j]], mean_probs[j], -j))
            label = LABELS[label]
        result[work_id] = {'true_label': rows[indices[0]]['label'], 'predicted_label': label,
                           'excerpt_count': len(indices), 'correct': label == rows[indices[0]]['label']}
    return result


def build_report(model_name, train, test, predicted, probabilities=None, elapsed=None, model_info=None):
    y_true = [r['label'] for r in test]
    per_precision, per_recall, per_f1, support = precision_recall_fscore_support(
        y_true, predicted, labels=LABELS, zero_division=0)
    novel_train = [r for r in train if not r['work_id'].startswith('demo-original-')]
    work_results = aggregate_by_work(test, predicted, probabilities)
    work_y = [result['true_label'] for result in work_results.values()]
    work_pred = [result['predicted_label'] for result in work_results.values()]
    chars = [len(r['text']) for r in novel_train]
    test_chars = [len(r['text']) for r in test]
    return {
        'model': model_name,
        'accuracy_excerpt_level': accuracy_score(y_true, predicted),
        'macro_f1_excerpt_level': f1_score(y_true, predicted, labels=LABELS, average='macro', zero_division=0),
        'accuracy_held_out_work_level': accuracy_score(work_y, work_pred),
        'macro_f1_held_out_work_level': f1_score(work_y, work_pred, labels=LABELS, average='macro', zero_division=0),
        'labels': LABELS,
        'confusion_matrix_excerpt_level': confusion_matrix(y_true, predicted, labels=LABELS).tolist(),
        'per_label_excerpt_metrics': {label: {'precision': float(per_precision[i]), 'recall': float(per_recall[i]),
                                               'f1': float(per_f1[i]), 'support': int(support[i])}
                                      for i, label in enumerate(LABELS)},
        'train_excerpt_count_including_demo': len(train),
        'train_real_novel_excerpt_count': len(novel_train),
        'train_real_novel_work_count': len({r['work_id'] for r in novel_train}),
        'test_excerpt_count': len(test),
        'test_work_count': len(work_results),
        'test_works': work_results,
        'mean_train_real_novel_chars': round(sum(chars) / len(chars), 1),
        'median_train_real_novel_chars': sorted(chars)[len(chars) // 2],
        'mean_test_chars': round(sum(test_chars) / len(test_chars), 1),
        'split': 'precomputed, grouped by complete source work; project-original demo excerpts train-only',
        'seed': 42,
        'limitations': 'Exploratory only: one held-out source work per genre, uneven source sizes, broad/subjective genre mappings, and historical text style differs from modern fiction.',
        **({'seconds': round(elapsed, 2)} if elapsed is not None else {}),
        **(model_info or {}),
    }


def save_report(name, report):
    path = ROOT / 'reports' / f'genre_novels_{name}_metrics.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def run_baseline(train, test):
    start = time.time()
    model = make_pipeline(
        TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=2, max_features=150000),
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    )
    model.fit([r['text'] for r in train], [r['label'] for r in train])
    predicted = model.predict([r['text'] for r in test]).tolist()
    probabilities = model.predict_proba([r['text'] for r in test]).tolist()
    joblib.dump(model, ROOT / 'models' / 'genre_baseline.joblib')
    report = build_report('genre_baseline', train, test, predicted, probabilities, time.time() - start,
                          {'features': 'char TF-IDF 1-3 grams; logistic regression'})
    save_report('baseline', report)


def run_rbt3(train, test, epochs=3, batch_size=4, max_length=256):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(6)
    start = time.time()
    label2id = {label: index for index, label in enumerate(LABELS)}
    cached = ROOT / '.cache' / 'huggingface' / 'hub' / 'models--hfl--rbt3' / 'snapshots'
    snapshots = sorted((p for p in cached.iterdir() if p.is_dir()), key=lambda p: p.name) if cached.exists() else []
    model_source = str(snapshots[-1]) if snapshots else 'hfl/rbt3'
    local_files_only = bool(snapshots)
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label2id,
        local_files_only=local_files_only)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    texts = [r['text'] for r in train]
    targets = [label2id[r['label']] for r in train]
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(texts)).tolist()
        losses = []
        for start_index in range(0, len(order), batch_size):
            indices = order[start_index:start_index + batch_size]
            inputs = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                               max_length=max_length, return_tensors='pt')
            labels = torch.tensor([targets[i] for i in indices])
            optimizer.zero_grad()
            loss = model(**inputs, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        print(f'epoch={epoch + 1} loss={sum(losses) / len(losses):.4f}', flush=True)

    model.eval()
    predicted, probabilities = [], []
    with torch.no_grad():
        for start_index in range(0, len(test), batch_size):
            batch = test[start_index:start_index + batch_size]
            inputs = tokenizer([r['text'] for r in batch], padding=True, truncation=True,
                               max_length=max_length, return_tensors='pt')
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            predicted.extend([LABELS[i] for i in logits.argmax(-1).tolist()])
            probabilities.extend(probs.tolist())
    model_dir = ROOT / 'models' / 'rbt3_genre'
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    report = build_report('rbt3_genre', train, test, predicted, probabilities, time.time() - start,
                          {'base_model': 'hfl/rbt3', 'base_model_revision': Path(model_source).name if local_files_only else 'downloaded current revision',
                           'epochs': epochs, 'batch_size': batch_size,
                           'max_length': max_length, 'device': 'cpu', 'model_path': 'models/rbt3_genre'})
    save_report('rbt3_metrics', report)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['baseline', 'rbt3', 'all'], default='all')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=256)
    args = parser.parse_args()
    train, test = load_splits()
    (ROOT / 'models').mkdir(exist_ok=True)
    if args.model in ('baseline', 'all'):
        run_baseline(train, test)
    if args.model in ('rbt3', 'all'):
        run_rbt3(train, test, args.epochs, args.batch_size, args.max_length)


if __name__ == '__main__':
    main()
