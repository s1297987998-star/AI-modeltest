"""Train the four-genre models, fit temperature scaling, and verify on unseen works.

Pipeline:
  1. train on `data/calib_train.json` (excerpts, work-disjoint);
  2. read logits for the calibration works — whole chapters for real novels, one
     chapter per generated work — and fit a single temperature T by minimising NLL;
  3. report accuracy / macro-F1 / NLL / Brier / ECE before and after scaling on the
     test works, which never took part in training or in fitting T.

Chapters, not 500-character excerpts, are the evaluation unit: that is what the app
actually scores, and it makes the novel and generated blocks comparable.

Usage:
    .\\.venv\\Scripts\\python.exe train_calibrate.py --model all
    .\\.venv\\Scripts\\python.exe train_calibrate.py --model baseline
"""
import argparse
import json
import math
import pickle
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
REPORTS = ROOT / 'reports'
MODELS = ROOT / 'models'
LABELS = ['校园', '悬疑', '科幻', '仙侠']
SEED = 42


# ---------------------------------------------------------------- data loading
def load_rows(name):
    path = DATA / f'{name}.json'
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}; run prepare_calibration_split.py first.')
    return json.loads(path.read_text(encoding='utf-8'))


def to_docs(rows, domain, budget=2000):
    """Build scoring documents of roughly one generated chapter.

    Generated rows are already one chapter each. Novel excerpts are concatenated in
    source order within a work until the character budget is reached, so the scored
    unit (~2000 characters) matches the length of a chapter the app produces instead
    of a 500-character excerpt or a 30,000-character whole book.
    """
    if domain == 'generated':
        return [{'id': row['id'], 'work_id': row['work_id'], 'label': row['label'],
                 'text': row['text'], 'title': row.get('title', '')} for row in rows]
    docs, current, current_work = [], [], None
    for row in rows:
        size = sum(len(item['text']) for item in current)
        if current and (row['work_id'] != current_work or size + len(row['text']) > budget):
            docs.append(current)
            current = []
        current_work = row['work_id']
        current.append(row)
    if current:
        docs.append(current)
    return [{'id': f"{items[0]['work_id']}-doc{index:03d}", 'work_id': items[0]['work_id'],
             'label': items[0]['label'], 'title': items[0].get('title', ''),
             'text': '\n'.join(item['text'] for item in items)}
            for index, items in enumerate(docs)]


# ------------------------------------------------------------------- training
def train_baseline(train, out_name='genre_baseline.joblib', seed=SEED):
    model = make_pipeline(
        TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=2, max_features=150000),
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=seed),
    )
    model.fit([row['text'] for row in train], [row['label'] for row in train])
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / out_name)
    return model


def coverage_rows(rows, section_chars=360, max_sections=4):
    """Expose head/middle/end evidence during training, without splitting test works.

    The old trainer truncates every row to its first 256 tokens, while the app
    scores the whole chapter with sliding windows. For training only, make short
    non-overlapping character sections, sampling at most four evenly across long
    generated chapters. Work ids and labels stay attached for leakage auditing.
    """
    covered = []
    for row in rows:
        text = row['text'].strip()
        if len(text) <= section_chars:
            covered.append(row)
            continue
        chunks = [text[start:start + section_chars]
                  for start in range(0, len(text), section_chars)
                  if len(text[start:start + section_chars]) >= 80]
        if len(chunks) > max_sections:
            indices = sorted({round(i * (len(chunks) - 1) / (max_sections - 1))
                              for i in range(max_sections)})
            chunks = [chunks[i] for i in indices]
        for index, chunk in enumerate(chunks):
            covered.append({**row, 'id': f"{row['id']}-section{index}",
                            'text': chunk, 'source_row_id': row['id'],
                            'training_view': 'full_coverage_section'})
    return covered


def train_rbt3(train, epochs=3, batch_size=4, max_length=256, out_name='rbt3_calib', seed=SEED,
               class_balanced_loss=False, init_from=None, learning_rate=2e-5):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    label2id = {label: index for index, label in enumerate(LABELS)}
    cached = ROOT / '.cache' / 'huggingface' / 'hub' / 'models--hfl--rbt3' / 'snapshots'
    snapshots = sorted((p for p in cached.iterdir() if p.is_dir()), key=lambda p: p.name) if cached.exists() else []
    if init_from:
        source = str(MODELS / init_from)
        if not (Path(source) / 'config.json').exists():
            raise FileNotFoundError(f'Fine-tuning source model does not exist: {source}')
        local_only = True
        print(f'  fine-tuning from {source}; lr={learning_rate}', flush=True)
    else:
        source = str(snapshots[-1]) if snapshots else 'hfl/rbt3'
        local_only = bool(snapshots)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label2id,
        local_files_only=local_only)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    texts = [row['text'] for row in train]
    targets = [label2id[row['label']] for row in train]
    loss_weights = None
    if class_balanced_loss:
        counts = Counter(targets)
        if set(counts) != set(range(len(LABELS))):
            raise ValueError('Class-balanced loss requires all four labels')
        # n / (K * n_c): average weight is one; rare campus/scifi examples are
        # not drowned out by the targeted suspense/xianxia augmentation.
        loss_weights = torch.tensor([len(targets) / (len(LABELS) * counts[i])
                                     for i in range(len(LABELS))], dtype=torch.float)
        print('  class weights:', {label: round(float(loss_weights[i]), 4) for i, label in enumerate(LABELS)}, flush=True)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(texts)).tolist()
        losses = []
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            inputs = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                               max_length=max_length, return_tensors='pt')
            labels = torch.tensor([targets[i] for i in indices])
            optimizer.zero_grad()
            outputs = model(**inputs, labels=labels)
            if loss_weights is None:
                loss = outputs.loss
            else:
                import torch.nn.functional as F
                loss = F.cross_entropy(outputs.logits, labels, weight=loss_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        print(f'  epoch {epoch + 1}/{epochs} loss={sum(losses) / len(losses):.4f}', flush=True)
    model.eval()
    out = MODELS / out_name
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return tokenizer, model


# --------------------------------------------------------------------- logits
def baseline_logits(model, texts):
    """LogisticRegression.decision_function returns columns in model.classes_ order, not LABELS order."""
    classifier = model[-1]
    order = [list(classifier.classes_).index(label) for label in LABELS]
    if sorted(classifier.classes_) != sorted(LABELS):
        raise ValueError(f'Baseline classes {list(classifier.classes_)} do not match {LABELS}')
    return np.asarray(model.decision_function(texts), dtype=float)[:, order]


def rbt3_window_logits(tokenizer, model, text, max_length=256, stride=64):
    import torch
    encoded = tokenizer(text, truncation=True, max_length=max_length, stride=stride,
                        return_overflowing_tokens=True, padding=True, return_tensors='pt')
    encoded.pop('overflow_to_sample_mapping', None)
    with torch.no_grad():
        return model(**encoded).logits.numpy()


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=-1, keepdims=True)


def collect_window_logits(kind, model, docs, max_length=256):
    """Window logits per document, computed once. Scoring at many temperatures reuses these."""
    if kind == 'baseline':
        logits = baseline_logits(model, [doc['text'] for doc in docs])
        return [logits[i:i + 1] for i in range(len(docs))]
    tokenizer, net = model
    return [rbt3_window_logits(tokenizer, net, doc['text'], max_length=max_length) for doc in docs]


def probabilities_from_windows(window_logits, temperature=1.0):
    """p = mean over windows of softmax(z / T): the same composition the app uses."""
    return np.asarray([softmax(windows / temperature).mean(axis=0) for windows in window_logits])


# -------------------------------------------------------------------- metrics
def nll(probs, indices):
    picked = np.clip(probs[np.arange(len(indices)), indices], 1e-12, 1.0)
    return float(-np.log(picked).mean())


def brier(probs, indices):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(indices)), indices] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def ece(probs, indices, bins=15):
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == indices).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def reliability(probs, indices, bins=10):
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == indices).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    table = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        table.append({'bin': f'{low:.1f}-{high:.1f}', 'count': int(mask.sum()),
                      'mean_confidence': float(confidence[mask].mean()) if mask.any() else None,
                      'accuracy': float(correct[mask].mean()) if mask.any() else None})
    return table


def summarize(probs, indices, docs=None, bins=15):
    predicted = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        indices, predicted, labels=range(len(LABELS)), zero_division=0)
    out = {
        'documents': int(len(indices)),
        'accuracy': float(accuracy_score(indices, predicted)),
        'macro_f1': float(f1_score(indices, predicted, labels=range(len(LABELS)), average='macro', zero_division=0)),
        'per_label': {label: {'precision': float(precision[i]), 'recall': float(recall[i]),
                              'f1': float(f1[i]), 'support': int(support[i])}
                      for i, label in enumerate(LABELS)},
        'confusion_matrix': confusion_matrix(indices, predicted, labels=range(len(LABELS))).tolist(),
        'nll': nll(probs, indices),
        'brier': brier(probs, indices),
        'ece_15bin': ece(probs, indices, bins),
        'mean_confidence': float(probs.max(axis=1).mean()),
        'mean_confidence_correct': float(probs.max(axis=1)[predicted == indices].mean()) if (predicted == indices).any() else None,
        'mean_confidence_wrong': float(probs.max(axis=1)[predicted != indices].mean()) if (predicted != indices).any() else None,
        'reliability_10bin': reliability(probs, indices, 10),
    }
    if docs is not None:
        groups = defaultdict(list)
        for position, doc in enumerate(docs):
            groups[doc['work_id']].append(position)
        correct = []
        detail = {}
        for work_id, positions in groups.items():
            mean_probs = probs[positions].mean(axis=0)
            label = LABELS[int(mean_probs.argmax())]
            truth = docs[positions[0]]['label']
            correct.append(label == truth)
            detail[work_id] = {'true': truth, 'predicted': label, 'documents': len(positions),
                               'confidence': float(mean_probs.max())}
        out['work_level'] = {'works': len(groups), 'accuracy': float(np.mean(correct)), 'detail': detail}

    # How the app's current uncertainty rule (core.assess_scores) behaves on this set.
    ordered = np.sort(probs, axis=1)
    top, second = ordered[:, -1], ordered[:, -2]
    flagged = (top < 0.45) | ((top - second) < 0.10)
    hit = predicted == indices
    out['app_rule_0.45_0.10'] = {
        'flagged_rate': float(flagged.mean()),
        'accuracy_when_flagged': float(hit[flagged].mean()) if flagged.any() else None,
        'accuracy_when_confident': float(hit[~flagged].mean()) if (~flagged).any() else None,
        'coverage_when_confident': float((~flagged).mean()),
    }
    return out


# -------------------------------------------------------------- temperature
def fit_temperature(probs_fn):
    """Single scalar T minimising NLL; probs_fn(T) -> (probs, indices)."""
    def objective(log_t):
        probs, indices = probs_fn(math.exp(log_t))
        return nll(probs, indices)

    result = minimize_scalar(objective, bounds=(math.log(0.05), math.log(20.0)), method='bounded',
                            options={'xatol': 1e-4})
    return float(math.exp(result.x)), float(result.fun)


def stability_diagnostics(windows, indices, docs):
    """How much does the fitted T move when the calibration works change?

    * per-work T: one temperature fitted on a single calibration work;
    * leave-one-work-out: fit on the other works, score the held-out one;
    * per-work accuracy: so a hard work is visible instead of hidden in an average.
    """
    groups = defaultdict(list)
    for position, doc in enumerate(docs):
        groups[doc['work_id']].append(position)

    per_work = {}
    for work_id, positions in groups.items():
        subset_windows = [windows[i] for i in positions]
        subset_indices = indices[positions]
        temperature, nll_value = fit_temperature(
            lambda T: (probabilities_from_windows(subset_windows, T), subset_indices))
        probs = probabilities_from_windows(subset_windows, 1.0)
        per_work[work_id] = {'temperature_fit_on_this_work': temperature,
                             'documents': len(positions),
                             'accuracy_at_T1': float((probs.argmax(1) == subset_indices).mean()),
                             'nll_at_T1': nll(probs, subset_indices),
                             'nll_at_fitted_T': nll_value}

    folds = []
    for work_id, positions in groups.items():
        keep = [i for i in range(len(docs)) if i not in positions]
        train_windows = [windows[i] for i in keep]
        train_indices = indices[keep]
        temperature, _ = fit_temperature(
            lambda T: (probabilities_from_windows(train_windows, T), train_indices))
        held_windows = [windows[i] for i in positions]
        held_indices = indices[positions]
        raw = summarize(probabilities_from_windows(held_windows, 1.0), held_indices)
        scaled = summarize(probabilities_from_windows(held_windows, temperature), held_indices)
        folds.append({'held_out_work': work_id, 'temperature_from_other_works': temperature,
                      'ece_at_T1': raw['ece_15bin'], 'ece_at_fitted_T': scaled['ece_15bin'],
                      'nll_at_T1': raw['nll'], 'nll_at_fitted_T': scaled['nll'],
                      'accuracy': raw['accuracy'], 'documents': len(positions)})

    temperatures = [item['temperature_fit_on_this_work'] for item in per_work.values()]
    return {
        'per_work': per_work,
        'per_work_temperature_min': min(temperatures),
        'per_work_temperature_max': max(temperatures),
        'leave_one_work_out': folds,
        'lowo_mean_ece_at_T1': float(np.mean([f['ece_at_T1'] for f in folds])),
        'lowo_mean_ece_at_fitted_T': float(np.mean([f['ece_at_fitted_T'] for f in folds])),
        'lowo_mean_nll_at_T1': float(np.mean([f['nll_at_T1'] for f in folds])),
        'lowo_mean_nll_at_fitted_T': float(np.mean([f['nll_at_fitted_T'] for f in folds])),
    }


# ---------------------------------------------------------------------- plots
def plot_reliability(panels, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    # Pick an installed CJK font so the Chinese labels render instead of tofu boxes.
    available = {font.name for font in fm.fontManager.ttflist}
    for candidate in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'SimSun'):
        if candidate in available:
            plt.rcParams['font.sans-serif'] = [candidate]
            break
    plt.rcParams['axes.unicode_minus'] = False

    rows = len(panels)
    fig, axes = plt.subplots(1, rows, figsize=(4.2 * rows, 4.0), squeeze=False)
    for axis, panel in zip(axes[0], panels):
        axis.plot([0, 1], [0, 1], linestyle='--', color='#999999', linewidth=1, label='完美校准')
        for series in panel['series']:
            xs = [b['mean_confidence'] for b in series['bins'] if b['count']]
            ys = [b['accuracy'] for b in series['bins'] if b['count']]
            axis.plot(xs, ys, marker='o', linewidth=1.6, markersize=4, label=series['label'])
        axis.set_title(panel['title'], fontsize=10)
        axis.set_xlabel('预测置信度')
        axis.set_ylabel('实际准确率')
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, loc='upper left')
    fig.suptitle('可靠性曲线：温度缩放前后', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_temperature_sensitivity(curves, path):
    """ECE and NLL as a function of T, for calibration and test sets side by side."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    available = {font.name for font in fm.fontManager.ttflist}
    for candidate in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'SimSun'):
        if candidate in available:
            plt.rcParams['font.sans-serif'] = [candidate]
            break
    plt.rcParams['axes.unicode_minus'] = False

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for column, domain in enumerate(('novel', 'generated')):
        for row, metric in enumerate(('ece', 'nll')):
            axis = axes[row][column]
            for series in curves[domain]:
                axis.plot(series['T'], series[metric], linewidth=1.8,
                          label=series['label'])
            axis.axvline(curves[domain][0]['fitted_T'], color='#d62728', linestyle=':', linewidth=1.2)
            axis.set_xscale('log')
            axis.set_xlabel('温度 T（对数轴）')
            axis.set_ylabel('ECE' if metric == 'ece' else 'NLL')
            axis.set_title(f"{'真实小说' if domain == 'novel' else '生成章节'}：{'ECE' if metric == 'ece' else 'NLL'}",
                           fontsize=10)
            axis.grid(alpha=0.25)
            if row == 0 and column == 0:
                axis.legend(fontsize=7)
    fig.suptitle('温度与校准误差：虚线为在标定作品上拟合出的 T', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['baseline', 'rbt3', 'all'], default='all')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--extra-train', default=None,
                        help='data/<name>.json to append to the training set (e.g. calib_generated_train)')
    parser.add_argument('--repeat-train', type=int, default=1,
                        help='repeat the real-novel training rows N times (re-balances character volume)')
    parser.add_argument('--tag', default='',
                        help="suffix for output files, e.g. '_mixed' keeps real-only outputs intact")
    parser.add_argument('--seed', type=int, default=SEED,
                        help='random seed for training; varying it gives an estimate of run-to-run variance')
    parser.add_argument('--coverage', choices=['head', 'sections'], default='head',
                        help='head: legacy first-window training; sections: training-only head/middle/end coverage')
    parser.add_argument('--class-balanced-loss', action='store_true',
                        help='use inverse-frequency cross-entropy weights after augmentation')
    parser.add_argument('--init-from', default=None,
                        help='existing models/<name> to continue fine-tuning instead of base RBT3')
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    args = parser.parse_args()

    train_rows = load_rows('calib_train')
    if args.repeat_train > 1:
        train_rows = train_rows * args.repeat_train
        print(f'real training rows repeated x{args.repeat_train}: {len(train_rows)}')
    if args.extra_train:
        extra_rows = load_rows(args.extra_train)
        train_rows = train_rows + extra_rows
        print(f'extra training rows from {args.extra_train}: {len(extra_rows)}')
    tag = args.tag
    source_train_rows = len(train_rows)
    if args.coverage == 'sections':
        train_rows = coverage_rows(train_rows)
        print(f'training coverage sections: {source_train_rows} source rows -> {len(train_rows)} rows')
    cal_novel = to_docs(load_rows('calib_cal'), 'novel')
    test_novel = to_docs(load_rows('calib_test'), 'novel')
    cal_gen = to_docs(load_rows('calib_generated_cal'), 'generated')
    test_gen = to_docs(load_rows('calib_generated_test'), 'generated')
    print(f'train rows={len(train_rows)} cal_novel_docs={len(cal_novel)} test_novel_docs={len(test_novel)} '
          f'cal_gen={len(cal_gen)} test_gen={len(test_gen)}')

    runs = []
    if args.model in ('baseline', 'all'):
        runs.append('baseline')
    if args.model in ('rbt3', 'all'):
        runs.append('rbt3')

    all_reports = {}
    for kind in runs:
        started = time.time()
        print(f'== training {kind}{tag} ==', flush=True)
        if kind == 'baseline':
            model = train_baseline(train_rows, f'genre_baseline{tag}.joblib', seed=args.seed)
        else:
            model = train_rbt3(train_rows, args.epochs, args.batch_size, args.max_length,
                               out_name=f'rbt3_calib{tag}', seed=args.seed,
                               class_balanced_loss=args.class_balanced_loss,
                               init_from=args.init_from, learning_rate=args.learning_rate)
        print(f'  trained in {time.time() - started:.0f}s', flush=True)

        windows = {}
        indices = {}
        for name, docs in (('cal_novel', cal_novel), ('test_novel', test_novel),
                           ('cal_gen', cal_gen), ('test_gen', test_gen)):
            print(f'  logits for {name}: {len(docs)} documents', flush=True)
            windows[name] = collect_window_logits(kind, model, docs, args.max_length)
            indices[name] = np.array([LABELS.index(doc['label']) for doc in docs])

        # Keep the raw window logits so temperature-convergence diagnostics can
        # re-fit T on subsets without re-running the model.
        with open(REPORTS / f'calibration_logits_{kind}{tag}.pkl', 'wb') as handle:
            pickle.dump({'windows': windows, 'indices': indices,
                         'docs': {'cal_novel': cal_novel, 'test_novel': test_novel,
                                  'cal_gen': cal_gen, 'test_gen': test_gen}}, handle)

        def probs_fn(set_name):
            return lambda T: (probabilities_from_windows(windows[set_name], T), indices[set_name])

        # Fit one temperature per calibration domain, using only calibration works.
        t_novel, nll_novel = fit_temperature(probs_fn('cal_novel'))
        t_gen, nll_gen = fit_temperature(probs_fn('cal_gen'))
        print(f'  T(novel cal)={t_novel:.3f}  T(generated cal)={t_gen:.3f}', flush=True)

        report = {
            'model': kind, 'tag': tag, 'extra_train': args.extra_train, 'seed': args.seed,
            'train': {'rows': len(train_rows), 'source_rows': source_train_rows,
                      'coverage': args.coverage, 'class_balanced_loss': args.class_balanced_loss,
                      'init_from': args.init_from, 'learning_rate': args.learning_rate,
                      'works': len({row['work_id'] for row in train_rows}),
                      'per_genre': dict(Counter(row['label'] for row in train_rows))},
            'calibration': {
                'novel_works': {'temperature': t_novel, 'nll_at_T': nll_novel,
                                'documents': len(cal_novel),
                                'works': sorted({d['work_id'] for d in cal_novel})},
                'generated_works': {'temperature': t_gen, 'nll_at_T': nll_gen,
                                    'documents': len(cal_gen),
                                    'works': sorted({d['work_id'] for d in cal_gen})},
            },
            'calibration_stability': {
                'novel': stability_diagnostics(windows['cal_novel'], indices['cal_novel'], cal_novel),
                'generated': stability_diagnostics(windows['cal_gen'], indices['cal_gen'], cal_gen),
            },
            'acceptance': {},
            'seconds': round(time.time() - started, 1),
        }
        panels = []
        for set_name, docs, key in (('test_novel', test_novel, 'novel_test'),
                                    ('test_gen', test_gen, 'generated_test')):
            set_indices = indices[set_name]
            # The oracle column fits T on the test set itself: diagnostic only, never usable.
            t_oracle, _ = fit_temperature(probs_fn(set_name))
            variants = {'T=1 (raw softmax)': 1.0,
                        f'T={t_novel:.3f} (fitted on novel cal)': t_novel,
                        f'T={t_gen:.3f} (fitted on generated cal)': t_gen,
                        f'T={t_oracle:.3f} (oracle, fitted on this test set)': t_oracle}
            block = {}
            series = []
            for label, T in variants.items():
                p = probabilities_from_windows(windows[set_name], T)
                metrics = summarize(p, set_indices, docs)
                block[label] = metrics
                series.append({'label': label, 'bins': metrics['reliability_10bin']})
            report['acceptance'][key] = block
            panels.append({'title': {'test_novel': '未参与校准的真实作品（文档单元）',
                                     'test_gen': '未参与校准的生成章节'}[set_name],
                           'series': series})

        MODELS.mkdir(exist_ok=True)
        # Which T would minimise each error on each set — exposes a fit that lands on the wrong side.
        grid = np.exp(np.linspace(np.log(0.05), np.log(5.0), 25))
        curves = {'novel': [], 'generated': []}
        for domain, cal_key, test_key in (('novel', 'cal_novel', 'test_novel'),
                                          ('generated', 'cal_gen', 'test_gen')):
            for label, key in (('标定作品', cal_key), ('验收作品', test_key)):
                ece_values, nll_values = [], []
                for T in grid:
                    p = probabilities_from_windows(windows[key], T)
                    ece_values.append(ece(p, indices[key]))
                    nll_values.append(nll(p, indices[key]))
                curves[domain].append({'label': label, 'T': grid.tolist(),
                                       'ece': ece_values, 'nll': nll_values,
                                       'fitted_T': t_novel if domain == 'novel' else t_gen})
        report['temperature_curves'] = {
            domain: [{**series, 'T': grid.tolist()} for series in series_list]
            for domain, series_list in curves.items()}
        plot_temperature_sensitivity(curves, REPORTS / f'calibration_temperature_sensitivity_{kind}{tag}.png')
        (MODELS / f'genre_calibration_{kind}{tag}.json').write_text(json.dumps({
            'model': kind, 'fit_on': 'work-disjoint calibration works only',
            'temperature_novel_calibration': t_novel,
            'temperature_generated_calibration': t_gen,
            'calibration_works': {'novel': sorted({d['work_id'] for d in cal_novel}),
                                  'generated': sorted({d['work_id'] for d in cal_gen})},
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'usage': 'p_calibrated = mean_windows(softmax(logits / T))',
        }, ensure_ascii=False, indent=2), encoding='utf-8')
        (REPORTS / f'calibration_metrics_{kind}{tag}.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        plot_reliability(panels, REPORTS / f'calibration_reliability_{kind}{tag}.png')
        all_reports[kind] = report
        print(json.dumps({key: {name: {m: round(v[m], 4) for m in ('accuracy', 'nll', 'brier', 'ece_15bin')}
                              for name, v in block.items()}
                          for key, block in report['acceptance'].items()},
                         ensure_ascii=False, indent=2), flush=True)

    (REPORTS / f'calibration_summary{tag}.json').write_text(
        json.dumps(all_reports, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()