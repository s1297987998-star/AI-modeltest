"""Generate round-2 chapters (82 expected) to bring each genre to 12 cal + 12 test.

Uses the same model, system prompt and length budget as the app / round 1, through
core.chat. Resumable: chapters already present in data/generated_calibration.json
are skipped. Each chapter is its own work; split is assigned to balance the genre
at 12 calibration and 12 test chapters.

Usage (from E:\\modeltest):
    .\\.venv\\Scripts\\python.exe expand_generated_chapters.py
    .\\.venv\\Scripts\\python.exe expand_generated_chapters.py --workers 5 --dry-run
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
from generated_chapter_specs_round2 import SPECS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CORPUS = DATA / 'generated_calibration.json'
DROPPED = DATA / 'generated_calibration_dropped.json'
REVIEW = ROOT / 'reports' / 'generated_calibration_review.csv'
LABELS = ['校园', '悬疑', '科幻', '仙侠']
TARGET_PER_SPLIT = 12
TARGET_CHARS = round1.TARGET_CHARS

write_lock = threading.Lock()


def load_json(path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding='utf-8'))


def assign_splits(existing, specs):
    """Balance each genre to TARGET_PER_SPLIT calibration + TARGET_PER_SPLIT test chapters."""
    counts = Counter((row['genre'], row['split']) for row in existing)
    order = {label: [s for s in specs if s['genre'] == label] for label in LABELS}
    planned = []
    for label in LABELS:
        items = order[label]
        cal, test = counts[(label, 'cal')], counts[(label, 'test')]
        for item in items:
            if cal <= test and cal < TARGET_PER_SPLIT:
                split = 'cal'
                cal += 1
            elif test < TARGET_PER_SPLIT:
                split = 'test'
                test += 1
            elif cal < TARGET_PER_SPLIT:
                split = 'cal'
                cal += 1
            else:
                split = None
            if split:
                planned.append({**item, 'split': split})
    return planned


def generate(spec, key, model, retries=3):
    prompt = round1.build_prompt(spec)
    body, error = '', ''
    for attempt in range(retries + 1):
        try:
            body = core.chat(key, model, prompt, max_tokens=6000)
        except Exception as exc:  # network / API failure -> retry
            error, body = str(exc), ''
            time.sleep(4 + attempt * 4)
            continue
        break
    if not body:
        return None, error or 'empty response'
    missing = TARGET_CHARS - core.text_length(body)
    if missing > 0:
        try:
            addition = core.chat(key, model,
                                 prompt + f'\n\n以下是已写正文：\n{body}\n'
                                          f'请紧接最后一句继续展开至少{missing}字，保持人物与时间线一致，'
                                          '不重复前文，不输出说明或标题。', max_tokens=6000)
            body = body + '\n\n' + addition
        except Exception as exc:  # keep the first pass; recorded in note
            error = f'continuation failed: {exc}'
    if core.text_length(body) < 800:
        return None, f'too short ({core.text_length(body)} chars)'
    return body, error


def write_corpus(rows, lock):
    with lock:
        CORPUS.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')


def rebuild_review(rows, dropped):
    """Keep existing human verdicts; append new chapters with empty verdict."""
    old = {}
    if REVIEW.exists():
        raw = REVIEW.read_bytes()
        for encoding in ('utf-8-sig', 'gb18030'):
            try:
                old_rows = list(csv.DictReader(raw.decode(encoding).splitlines()))
                break
            except UnicodeDecodeError:
                continue
        else:
            old_rows = []
        for item in old_rows:
            old[item['id']] = (item.get('confirmed_genre', ''), item.get('verdict', ''))

    dropped_ids = {row['id'] for row in dropped}
    ordered = list(rows) + [row for row in dropped if row['id'] not in {r['id'] for r in rows}]
    with REVIEW.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'split', 'spec_genre', 'chars', 'preview_180', 'confirmed_genre', 'verdict'])
        for row in ordered:
            confirmed, verdict = old.get(row['id'], ('', ''))
            writer.writerow([row['id'], row['split'], row['genre'],
                             row.get('actual_chars', len(row['text'])),
                             row['text'][:180].replace('\n', ' '),
                             confirmed or row['genre'], verdict or ('drop' if row['id'] in dropped_ids else '')])
    return len(ordered), sum(1 for row in ordered if row['id'] in old and old[row['id']][1].strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='LongCat-2.5')
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    rows = load_json(CORPUS, [])
    dropped = load_json(DROPPED, [])
    present = {row['id'] for row in rows}
    pending_specs = [spec for spec in SPECS if spec['id'] not in present]
    planned = assign_splits(rows, pending_specs)
    print(f'existing chapters: {len(rows)}; to generate: {len(planned)}')
    plan_counts = Counter((item['genre'], item['split']) for item in planned)
    print('planned:', dict(plan_counts))
    if args.dry_run:
        return

    key = core.configured_api_key()
    if not key:
        raise SystemExit('未配置 LONGCAT_API_KEY。')

    started = time.time()
    failures = []
    done = 0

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
            row = {
                **spec, 'genre': spec['genre'], 'text': body, 'requested_chars': TARGET_CHARS,
                'actual_chars': core.text_length(body), 'model': args.model,
                'prompt': round1.build_prompt(spec), 'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                'label_status': 'auto_from_generation_spec_pending_human_review',
                'note': '与 app 生成器同模型、同系统提示、同字数预算；标签来自生成设定，需人工复核。',
                'round': 2,
            }
            with write_lock:
                rows.append(row)
                CORPUS.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f"ok   {spec['id']} {row['actual_chars']} chars ({done}/{len(planned)}) "
                  f"elapsed={time.time() - started:.0f}s", flush=True)

    if failures:
        (ROOT / 'reports' / 'generated_chapters_failures.json').write_text(
            json.dumps(failures, ensure_ascii=False, indent=2), encoding='utf-8')
    total, reviewed = rebuild_review(rows, dropped)
    print(f'generated {len(planned) - len(failures)}/{len(planned)}; failures={len(failures)}; '
          f'corpus={len(rows)} chapters; review sheet={total} rows ({reviewed} with existing verdicts)')
    print('per genre/split:', dict(Counter((row['genre'], row['split']) for row in rows)))


if __name__ == '__main__':
    main()