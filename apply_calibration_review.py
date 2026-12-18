"""Apply the human review sheets to the generated text corpora.

Two sheets are honoured:
  * reports/generated_calibration_review.csv -> data/generated_calibration.json (cal/test split)
  * reports/generated_train_review.csv       -> data/generated_train.json (training-only split)

Columns:
    verdict           keep | relabel | drop  (empty = still pending review)
    confirmed_genre   target label, only used when verdict == relabel

A "relabel" whose confirmed_genre equals the current genre (the column is
pre-filled with the generation-spec genre) is treated as keep and recorded in
`relabel_same_genre_treated_as_keep`.

`keep` / `relabel` mark the row as human-confirmed; `drop` moves the row to
data/generated_calibration_dropped.json so it can no longer enter any split.

Usage:
    .\\.venv\\Scripts\\python.exe apply_calibration_review.py
    .\\.venv\\Scripts\\python.exe apply_calibration_review.py --review other.csv --dry-run
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CORPUS = DATA / 'generated_calibration.json'
TRAIN_CORPUS = DATA / 'generated_train.json'
DROPPED = DATA / 'generated_calibration_dropped.json'
REVIEW = ROOT / 'reports' / 'generated_calibration_review.csv'
TRAIN_REVIEW = ROOT / 'reports' / 'generated_train_review.csv'
LABELS = ['校园', '悬疑', '科幻', '仙侠']
PENDING = 'auto_from_generation_spec_pending_human_review'
CONFIRMED = 'human_confirmed'
VERDICTS = {'keep', 'relabel', 'drop'}


def read_sheet(path):
    """Excel on a Chinese Windows often saves the sheet as GBK/GB18030, so detect instead of assuming."""
    raw = Path(path).read_bytes()
    for encoding in ('utf-8-sig', 'utf-8', 'gb18030', 'utf-16'):
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        rows = list(csv.DictReader(text.splitlines()))
        if rows and rows[0].get('id'):
            return rows, encoding
    raise SystemExit(f'无法按 utf-8 / gb18030 解析复核表：{path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--review', default=str(REVIEW))
    parser.add_argument('--train-review', default=str(TRAIN_REVIEW))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    rows = json.loads(CORPUS.read_text(encoding='utf-8'))
    train_exists = TRAIN_CORPUS.exists()
    train_rows = json.loads(TRAIN_CORPUS.read_text(encoding='utf-8')) if train_exists else []
    index = {row['id']: ('cal', row) for row in rows}
    index.update({row['id']: ('train', row) for row in train_rows})

    sheets = []
    review_path = Path(args.review)
    if not review_path.exists():
        raise SystemExit(f'找不到复核表：{review_path}')
    for path in (Path(args.review), Path(args.train_review)):
        if path.exists():
            sheet, sheet_encoding = read_sheet(path)
            print(f'复核表 {path.name}：编码 {sheet_encoding}，共 {len(sheet)} 行')
            sheets.append(sheet)

    already_dropped = set()
    if DROPPED.exists():
        already_dropped = {row['id'] for row in json.loads(DROPPED.read_text(encoding='utf-8'))}

    sheet_rows = [item for sheet in sheets for item in sheet]
    unknown = [item['id'] for item in sheet_rows
               if item.get('id', '').strip() not in index
               and item.get('id', '').strip() not in already_dropped]
    if unknown:
        raise SystemExit(f'复核表里有不认识的 id：{unknown}')
    skipped_dropped = sum(1 for item in sheet_rows if item.get('id', '').strip() in already_dropped)
    if skipped_dropped:
        print(f'跳过 {skipped_dropped} 行：这些章节之前已按 drop 移出，重跑不会重复处理。')

    stats = {'cal': Counter(), 'train': Counter()}
    coerced_same, drop_rows = [], []
    for item in sheet_rows:
        row_id = item['id'].strip()
        if row_id in already_dropped:
            continue
        bucket, row = index[row_id]
        verdict = (item.get('verdict') or '').strip().lower()
        target = (item.get('confirmed_genre') or '').strip()
        if verdict == '':
            row['label_status'] = PENDING
            stats[bucket]['still_pending'] += 1
            continue
        if verdict not in VERDICTS:
            raise SystemExit(f"{row['id']}: verdict 只能是 keep/relabel/drop，现在是 {verdict!r}")
        if verdict == 'relabel':
            if target not in LABELS:
                raise SystemExit(f"{row['id']}: relabel 需要在 confirmed_genre 写四题材之一，现在是 {target!r}")
            if target == row['genre']:
                coerced_same.append(row['id'])
                row['label_status'] = CONFIRMED
                row['review_verdict'] = 'keep'
                row['reviewed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
                stats[bucket]['keep'] += 1
                continue
        if verdict == 'drop':
            row['review_verdict'] = 'drop'
            row['reviewed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
            drop_rows.append(row)
            stats[bucket]['drop'] += 1
            continue
        if verdict == 'relabel':
            row['genre_before_review'] = row['genre']
            row['genre'] = target
            stats[bucket]['relabel'] += 1
        else:
            stats[bucket]['keep'] += 1
        row['label_status'] = CONFIRMED
        row['review_verdict'] = verdict
        row['reviewed_at'] = time.strftime('%Y-%m-%d %H:%M:%S')

    drop_ids = {row['id'] for row in drop_rows}
    remaining = [row for row in rows if row['id'] not in drop_ids]
    train_remaining = [row for row in train_rows if row['id'] not in drop_ids]
    coverage = {label: {'cal': sum(r['genre'] == label and r['split'] == 'cal' for r in remaining),
                        'test': sum(r['genre'] == label and r['split'] == 'test' for r in remaining)}
                for label in LABELS}
    summary = {'cal_and_test_sheet': dict(stats['cal']), 'train_sheet': dict(stats['train']),
               'relabel_same_genre_treated_as_keep': coerced_same,
               'coverage_after_review': coverage,
               'train_per_genre': dict(Counter(r['genre'] for r in train_remaining)),
               'dropped_total': len(already_dropped) + len(drop_rows)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    thin = [label for label, counts in coverage.items() if not counts['cal'] or not counts['test']]
    if thin:
        print(f'警告：以下题材在 drop 后缺少校准或验收章节：{thin}')
    if args.dry_run:
        print('dry-run，未写入文件。')
        return
    if drop_rows:
        existing = json.loads(DROPPED.read_text(encoding='utf-8')) if DROPPED.exists() else []
        DROPPED.write_text(json.dumps(existing + drop_rows, ensure_ascii=False, indent=2), encoding='utf-8')
    CORPUS.write_text(json.dumps(remaining, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已写入 {CORPUS}（{len(remaining)} 章）')
    if train_exists:
        TRAIN_CORPUS.write_text(json.dumps(train_remaining, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'已写入 {TRAIN_CORPUS}（{len(train_remaining)} 章）')
    if drop_rows:
        print(f'已移出 {len(drop_rows)} 章到 {DROPPED}')


if __name__ == '__main__':
    main()