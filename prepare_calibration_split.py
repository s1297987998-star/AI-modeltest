"""Build a work-disjoint three-way split: train / calibration / test.

Every real work comes from `data/genre_novels_raw/` (the original 14 plus the
works added by `expand_genre_corpus.py`). Generated-style chapters from
`data/generated_calibration.json` form two extra, separate blocks: calibration
chapters (used to fit temperature) and test chapters (never used for fitting).

Rules enforced here:
  * a complete source work never appears in more than one split;
  * every genre occurs in train, calibration and test;
  * generated calibration works and generated test works are different works;
  * every row keeps its work_id, source, licence and genre rationale for audit.

Usage:
    .\\.venv\\Scripts\\python.exe prepare_calibration_split.py
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from prepare_genre_corpus import clean_wikitext, make_chunks

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RAW_DIR = DATA / 'genre_novels_raw'
LABELS = ['校园', '悬疑', '科幻', '仙侠']
SEED = 42
CHUNK_SIZE = 500
MIN_CHUNK = 240
MIN_EXCERPTS = 12   # works smaller than this stay in training only


def load_raw_works():
    works = {}
    for path in sorted(RAW_DIR.glob('*.json')):
        raw = json.loads(path.read_text(encoding='utf-8'))
        meta = raw['metadata']
        if meta.get('genre') not in LABELS:
            raise ValueError(f'{path.name}: genre {meta.get("genre")!r} is not one of {LABELS}')
        works[raw['work_id']] = raw
    if not works:
        raise ValueError('No raw works found; run prepare_genre_corpus.py / expand_genre_corpus.py first.')
    return works


def work_excerpts(work_id, raw):
    meta = raw['metadata']
    rows = []
    for chapter in raw['chapters']:
        cleaned = clean_wikitext(chapter['wikitext'])
        for index, part in enumerate(make_chunks(cleaned, CHUNK_SIZE, MIN_CHUNK)):
            rows.append({
                'id': f"{work_id}-{chapter.get('revision_id', index)}-{index:03d}",
                'text': part, 'label': meta['genre'], 'work_id': work_id,
                'domain': 'novel', 'title': meta.get('title', work_id),
                'author': meta.get('author', ''), 'year': meta.get('year', ''),
                'rationale': meta.get('rationale', ''),
                'source_url': chapter.get('url', ''),
                'revision_id': chapter.get('revision_id', ''),
                'license': raw.get('text_license', ''),
                'attribution': f"{meta.get('author', '')}; Wikisource contributors; {chapter.get('url', '')}",
            })
    return rows


def assign_splits(works, counts):
    """Assign whole works to splits.

    Works with very few excerpts (short chapters, partial scans) are kept in training
    only, so a held-out or calibration slot is never filled by a work that carries
    almost no evidence. One calibration work per genre; one test work for small
    genres, two when the genre has enough works.
    """
    by_genre = defaultdict(list)
    for work_id, raw in works.items():
        by_genre[raw['metadata']['genre']].append(work_id)
    rng = random.Random(SEED)
    assignment, plan = {}, {}
    for genre in LABELS:
        work_ids = sorted(by_genre[genre])
        eligible = [work_id for work_id in work_ids if counts[work_id] >= MIN_EXCERPTS]
        if len(eligible) < 3:
            raise ValueError(f'{genre} has only {len(eligible)} works with >= {MIN_EXCERPTS} excerpts; '
                             'add another source work before relying on a work-level split.')
        rng.shuffle(eligible)
        test_count = 1 if len(eligible) <= 3 else 2
        cal_works = eligible[:1]
        test_works = eligible[1:1 + test_count]
        train_works = [work_id for work_id in work_ids if work_id not in cal_works + test_works]
        for work_id in cal_works:
            assignment[work_id] = 'cal'
        for work_id in test_works:
            assignment[work_id] = 'test'
        for work_id in train_works:
            assignment[work_id] = 'train'
        plan[genre] = {'eligible': eligible, 'cal': cal_works, 'test': test_works, 'train': train_works,
                       'small_train_only': [w for w in work_ids if counts[w] < MIN_EXCERPTS]}
    return assignment, plan


def _generated_row(row):
    if row['label_status'] not in ('auto_from_generation_spec_pending_human_review', 'human_confirmed'):
        raise ValueError(f"Unexpected label_status for {row['id']}: {row['label_status']}")
    return {
        'id': row['id'], 'text': row['text'], 'label': row['genre'], 'work_id': row['work_id'],
        'domain': 'generated', 'split': row['split'], 'title': row['title'],
        'author': f"项目生成器（{row['model']}）",
        'year': row['generated_at'][:4], 'rationale': row['premise'],
        'source_url': '', 'revision_id': '', 'license': '本项目生成的校准文本，非真实出版物',
        'attribution': f"本机 LongCat 调用生成；设定：{row['premise']}",
        'label_status': row['label_status'], 'actual_chars': row['actual_chars'],
        'round': row.get('round', 2),
    }


def load_generated():
    path = DATA / 'generated_calibration.json'
    if not path.exists():
        raise FileNotFoundError('Missing data/generated_calibration.json; run build_generated_calibration.py first.')
    rows = json.loads(path.read_text(encoding='utf-8'))
    if not rows:
        raise ValueError('generated_calibration.json is empty.')
    return [_generated_row(row) for row in rows]


def load_generated_train():
    """Training-only generated chapters (round 3). They never enter cal/test."""
    path = DATA / 'generated_train.json'
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding='utf-8'))
    out = []
    for row in rows:
        if row.get('split') != 'train':
            raise ValueError(f"generated_train row {row['id']} must have split='train'")
        out.append(_generated_row(row))
    return out


def main():
    works = load_raw_works()
    work_rows = {}
    for work_id, raw in works.items():
        rows = work_excerpts(work_id, raw)
        if not rows:
            raise ValueError(f'{work_id} produced no excerpts.')
        work_rows[work_id] = rows
    counts = {work_id: len(rows) for work_id, rows in work_rows.items()}
    assignment, plan = assign_splits(works, counts)
    train, cal, test = [], [], []
    for work_id, rows in work_rows.items():
        {'train': train, 'cal': cal, 'test': test}[assignment[work_id]].extend(rows)

    demos = json.loads((DATA / 'demo.json').read_text(encoding='utf-8-sig'))
    for index, row in enumerate(demos):
        train.append({**row, 'id': f'demo-{index:03d}', 'work_id': f'demo-original-{index:03d}',
                      'domain': 'demo', 'title': '项目原创演示样本', 'author': '项目原创', 'year': '',
                      'rationale': 'Short project-authored seed example.', 'source_url': '',
                      'revision_id': '', 'license': 'Project-original demo text',
                      'attribution': 'Created for this project'})

    generated = load_generated()
    gen_cal = [row for row in generated if row['split'] == 'cal']
    gen_test_rows = [row for row in generated if row['split'] == 'test']
    if len(gen_cal) + len(gen_test_rows) != len(generated):
        raise ValueError('Generated rows must be labelled cal or test.')

    gen_train = load_generated_train()
    gen_train_works = {row['work_id'] for row in gen_train}

    novel_works = {row['work_id'] for row in train + cal + test}
    gen_works = {row['work_id'] for row in gen_cal} | {row['work_id'] for row in gen_test_rows} | gen_train_works
    if novel_works & gen_works:
        raise ValueError('Generated work ids collide with novel work ids.')
    if {row['work_id'] for row in gen_cal} & {row['work_id'] for row in gen_test_rows}:
        raise ValueError('A generated work appears in both calibration and test.')
    if gen_train_works & ({row['work_id'] for row in gen_cal} | {row['work_id'] for row in gen_test_rows}):
        raise ValueError('A generated training work is also used for calibration or test.')
    if len(gen_train_works) != len(gen_train):
        raise ValueError('Duplicate work ids in generated training chapters.')

    for name, rows in (('train', train), ('cal', cal), ('test', test),
                       ('generated calibration', gen_cal), ('generated test', gen_test_rows),
                       ('generated train', gen_train)):
        coverage = {label: sum(r['label'] == label for r in rows) for label in LABELS}
        if rows and not all(coverage.values()):
            raise ValueError(f'{name} is missing a genre: {coverage}')
        print(f'{name}: {len(rows)} rows, genres {coverage}')

    # Two different split definitions must never share a work.
    all_ids = {**{w: 'train' for w in {r['work_id'] for r in train}},
               **{w: 'cal' for w in {r['work_id'] for r in cal}},
               **{w: 'test' for w in {r['work_id'] for r in test}}}
    for work_id, split in assignment.items():
        if all_ids.get(work_id) != split:
            raise ValueError(f'Work leakage for {work_id}: expected {split}, found {all_ids.get(work_id)}')

    DATA.mkdir(exist_ok=True)
    for name, rows in (('calib_train', train), ('calib_cal', cal), ('calib_test', test),
                       ('calib_generated_cal', gen_cal), ('calib_generated_test', gen_test_rows),
                       ('calib_generated_train', gen_train)):
        (DATA / f'{name}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')

    def summarize(rows):
        works_in = Counter(r['work_id'] for r in rows)
        return {'rows': len(rows), 'works': len(works_in),
                'mean_chars': round(sum(len(r['text']) for r in rows) / len(rows), 1),
                'per_genre': {label: sum(r['label'] == label for r in rows) for label in LABELS},
                'works_per_genre': {label: sorted({r['work_id'] for r in rows if r['label'] == label})
                                    for label in LABELS}}

    manifest = {
        'seed': SEED, 'chunk_chars_target': CHUNK_SIZE, 'min_chunk': MIN_CHUNK,
        'split_unit': 'complete source work',
        'work_assignment': assignment,
        'work_excerpt_counts': counts,
        'min_excerpts_for_holdout': MIN_EXCERPTS,
        'per_genre_plan': plan,
        'train': summarize(train), 'cal_novel': summarize(cal), 'test_novel': summarize(test),
        'cal_generated': summarize(gen_cal), 'test_generated': summarize(gen_test_rows),
        'train_generated': summarize(gen_train) if gen_train else None,
        'notes': [
            'Real works: 21 public-domain works from zh.wikisource.org, grouped by complete work.',
            'Generated calibration/test rows: chapters written by this project\'s own generator; labels are human_confirmed after review (or pending).',
            'Generated train rows (round 3): training-only generated-style chapters; never used for fitting temperature or for acceptance.',
            'Demo rows are short project-original seeds kept in training only, as before.',
            'Test works were never used for training or for fitting temperature.',
        ],
    }
    (ROOT / 'reports' / 'calibration_split.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in ('train', 'cal_novel', 'test_novel',
                                               'cal_generated', 'test_generated')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()