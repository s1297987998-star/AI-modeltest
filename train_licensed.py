"""Train an isolated baseline on the licensed corpus.

This model is intentionally separate from models/baseline.joblib: the licensed
corpus uses its source genres (1920s-fiction and qing-novel), not the app's
interactive four-genre taxonomy.
"""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent


def main():
    rows = json.loads((ROOT / 'data' / 'licensed_novels.json').read_text(encoding='utf-8'))
    train = [row for row in rows if row.get('split') == 'train']
    test = [row for row in rows if row.get('split') == 'test']
    train_works = {row['work_id'] for row in train}
    test_works = {row['work_id'] for row in test}
    if train_works & test_works:
        raise ValueError('Work leakage detected between licensed train and test splits.')
    labels = sorted({row['genre'] for row in rows})
    if set(row['genre'] for row in train) != set(labels) or set(row['genre'] for row in test) != set(labels):
        raise ValueError('Every licensed source genre must occur in both splits.')
    model = make_pipeline(
        TfidfVectorizer(analyzer='char', ngram_range=(1, 3), min_df=2),
        LogisticRegression(max_iter=500, class_weight='balanced'),
    )
    model.fit([row['text'] for row in train], [row['genre'] for row in train])
    predicted = model.predict([row['text'] for row in test])
    y = [row['genre'] for row in test]
    (ROOT / 'models').mkdir(exist_ok=True)
    joblib.dump(model, ROOT / 'models' / 'licensed_baseline.joblib')
    report = {
        'model': 'licensed_baseline',
        'accuracy': accuracy_score(y, predicted),
        'macro_f1': f1_score(y, predicted, average='macro'),
        'labels': labels,
        'confusion_matrix': confusion_matrix(y, predicted, labels=labels).tolist(),
        'train_count': len(train), 'test_count': len(test),
        'train_work_count': len(train_works), 'test_work_count': len(test_works),
        'split': 'grouped by work_id',
        'license': 'Underlying works: US public domain; Wikisource transcription contributions: CC BY-SA 4.0',
        'source': 'HenryYHong/dushu tests/corpus/zh/public-domain',
        'note': 'Only 3 held-out works; exploratory results, not a reliable estimate of generalization. Labels are source literary-period categories, not the app genres.',
    }
    (ROOT / 'reports').mkdir(exist_ok=True)
    (ROOT / 'reports' / 'licensed_baseline_metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
