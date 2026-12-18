"""Evaluate old/new classifiers on fixed, non-training acceptance sets.

All scores use the app's current T=1 composition. The new 20 boundary prompts,
2 new real xianxia books, original 44 generated acceptance chapters, original
68 real documents, and the 16 large-model first drafts remain distinct blocks.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import core
import train_calibrate as tc

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'


def generated_docs(name):
    return tc.to_docs(json.loads((DATA / f'{name}.json').read_text(encoding='utf-8')), 'generated')


def real_docs(name):
    return tc.to_docs(json.loads((DATA / f'{name}.json').read_text(encoding='utf-8')), 'novel')


def large_model_docs():
    rows = json.loads((DATA / 'large_model_eval.json').read_text(encoding='utf-8'))
    return [{'id': row['id'], 'work_id': row['id'], 'label': row['genre'],
             'title': row['title'], 'text': row['base_body']} for row in rows]


def load_sets():
    return {
        'boundary_test': generated_docs('boundary_generated_test'),
        'boundary_real_test': real_docs('boundary_real_test'),
        'original_real_test': real_docs('calib_test'),
        'original_generated_test': generated_docs('calib_generated_test'),
        'large_model_first_drafts': large_model_docs(),
    }


def predict_docs(kind, docs):
    probs, details = [], []
    for n, doc in enumerate(docs, 1):
        scores, _ = core.predict(doc['text'], model_kind=kind)
        p = [float(scores[label]) for label in core.GENRES]
        probs.append(p)
        details.append({'id': doc['id'], 'work_id': doc['work_id'], 'title': doc.get('title', ''),
                        'true': doc['label'], 'predicted': core.GENRES[int(np.argmax(p))],
                        'scores': dict(zip(core.GENRES, p)), 'chars': len(doc['text'])})
    return np.asarray(probs), details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=[core.CREATIVE_CLASSIFIER_KIND])
    parser.add_argument('--output', default='boundary_comparison.json')
    args = parser.parse_args()
    sets = load_sets()
    report_path = ROOT / 'reports' / args.output
    report = {'probability_rule': 'T=1; mean_windows(softmax(logits))',
              'training_exclusion': ['data/large_model_eval.json', 'boundary_generated_test.json',
                                     'boundary_real_test.json'],
              'models': {}, 'set_sizes': {name: len(docs) for name, docs in sets.items()}}
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding='utf-8'))
        if previous.get('set_sizes') == report['set_sizes']:
            report['models'].update(previous.get('models', {}))
    for kind in args.models:
        print(f'== {kind} ==', flush=True)
        result = {}
        for name, docs in sets.items():
            probs, details = predict_docs(kind, docs)
            indices = np.asarray([core.GENRES.index(doc['label']) for doc in docs])
            metrics = tc.summarize(probs, indices, docs)
            result[name] = {'metrics': metrics, 'predictions': details}
            if name == 'boundary_test':
                groups = {}
                for group in ('campus_mystery', 'campus_control', 'xianxia'):
                    positions = [i for i, doc in enumerate(docs) if doc['id'].startswith({'campus_mystery': 'cm_', 'campus_control': 'cc_', 'xianxia': 'xx_'}[group])]
                    groups[group] = tc.summarize(probs[positions], indices[positions], [docs[i] for i in positions])
                    groups[group]['mean_target_probability'] = float(probs[positions, indices[positions]].mean())
                result[name]['groups'] = groups
            print(name, 'accuracy', round(metrics['accuracy'], 4),
                  'macro_f1', round(metrics['macro_f1'], 4), flush=True)
        report['models'][kind] = result
        (ROOT / 'reports' / args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
