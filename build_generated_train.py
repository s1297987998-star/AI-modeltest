"""Generate round-3 chapters (64 expected) as TRAINING-ONLY generated-style text.

Same generator pipeline as round 1/2 (core.chat, LongCat-2.5, same system prompt,
same ~1300-char budget). Every row is written to data/generated_train.json with
split='train'. These chapters are never used to fit the temperature or to validate;
they only enter the classifier's training set (see prepare_calibration_split.py).

Review sheet: reports/generated_train_review.csv (separate from the cal/test sheet
so the already-filled calibration review sheet is not touched).

Usage (from E:\\modeltest):
    .\\.venv\\Scripts\\python.exe build_generated_train.py --workers 5
    .\\.venv\\Scripts\\python.exe build_generated_train.py --dry-run
"""
import argparse
import concurrent.futures as cf
import csv
import json
import threading
import time
from collections import Counter
from pathlib import Path

import build_generated_calibration as round1
import core
from expand_generated_chapters import generate
from generated_chapter_specs_round3 import SPECS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = DATA / 'generated_train.json'
REVIEW = ROOT / 'reports' / 'generated_train_review.csv'
TARGET_CHARS = round1.TARGET_CHARS
PENDING = 'auto_from_generation_spec_pending_human_review'
write_lock = threading.Lock()


def load_existing():
    if OUT.exists():
        return json.loads(OUT.read_text(encoding='utf-8'))
    return []


def rebuild_review(rows):
    old = {}
    if REVIEW.exists():
        raw = REVIEW.read_bytes()
        for encoding in ('utf-8-sig', 'gb18030'):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        for item in csv.DictReader(text.splitlines()):
            old[item['id']] = (item.get('confirmed_genre', ''), item.get('verdict', ''))
    with REVIEW.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'split', 'spec_genre', 'chars', 'preview_180', 'confirmed_genre', 'verdict'])
        for row in rows:
            confirmed, verdict = old.get(row['id'], ('', ''))
            writer.writerow([row['id'], row['split'], row['genre'], row.get('actual_chars', len(row['text'])),
                             row['text'][:180].replace('\n', ' '), confirmed or row['genre'], verdict])
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='LongCat-2.5')
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    rows = load_existing()
    present = {row['id'] for row in rows}
    planned = [spec for spec in SPECS if spec['id'] not in present]
    print(f'existing train chapters: {len(rows)}; to generate: {len(planned)}')
    print('planned per genre:', dict(Counter(item['genre'] for item in planned)))
    if args.dry_run:
        return

    key = core.configured_api_key()
    if not key:
        raise SystemExit('未配置 LONGCAT_API_KEY。')
    started = time.time()
    failures, done = [], 0

    def task(item):
        body, error = generate(item, key, args.model)
        return item, body, error

    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(task, item): item for item in planned}
        for future in cf.as_completed(futures):
            item = futures[future]
            try:
                spec, body, error = future.result()
            except Exception as exc:  # unexpected worker error
                failures.append((item['id'], str(exc)))
                print(f"FAIL {item['id']}: {exc}", flush=True)
                continue
            done += 1
            if not body:
                failures.append((spec['id'], error))
                print(f"FAIL {spec['id']} ({done}/{len(planned)}): {error}", flush=True)
                continue
            row = {**spec, 'split': 'train', 'text': body, 'requested_chars': TARGET_CHARS,
                   'actual_chars': core.text_length(body), 'model': args.model,
                   'prompt': round1.build_prompt(spec), 'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                   'label_status': PENDING, 'round': 3,
                   'note': '训练专用生成风格章节；标签来自生成设定，未人工确认前不参与校准/验收。'}
            with write_lock:
                rows.append(row)
                OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f"ok   {spec['id']} {row['actual_chars']} chars ({done}/{len(planned)}) "
                  f"elapsed={time.time() - started:.0f}s", flush=True)

    if failures:
        (ROOT / 'reports' / 'generated_train_failures.json').write_text(
            json.dumps(failures, ensure_ascii=False, indent=2), encoding='utf-8')
    total = rebuild_review(rows)
    print(f'generated {len(planned) - len(failures)}/{len(planned)}; failures={len(failures)}; '
          f'corpus={len(rows)}; review rows={total}')
    print('per genre:', dict(Counter(row['genre'] for row in rows)))


if __name__ == '__main__':
    main()