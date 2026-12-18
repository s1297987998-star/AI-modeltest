"""Freeze the new real works without changing the original calibration/test split.

Three works become additional training data. Two additional xianxia works remain
an independent real-novel test. Generated boundary train/test rows are selected
only after review, and never merged with large_model_eval.json.
"""
import json
from collections import Counter
from pathlib import Path

import prepare_calibration_split as prep
from boundary_training_specs import SPECS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
REAL_TRAIN = ['mystery-bao-gong-an', 'xianxia-five-flowers', 'xianxia-seven-swords']
REAL_TEST = ['xianxia-flying-sword', 'xianxia-investiture-gods']
SOURCE_IDS = REAL_TRAIN + REAL_TEST


def write_json(name, rows):
    (DATA / f'{name}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    # Guard the pre-existing work-disjoint split, rather than silently rerunning its
    # random allocator after adding books and calling the result a comparable test.
    old = json.loads((ROOT / 'reports' / 'calibration_split.json').read_text(encoding='utf-8'))
    assert not set(old['work_assignment']) & set(SOURCE_IDS)
    original_gen_test = json.loads((DATA / 'calib_generated_test.json').read_text(encoding='utf-8'))
    assert not set(SOURCE_IDS) & {r['work_id'] for r in original_gen_test}

    real = {}
    for work_id in SOURCE_IDS:
        path = DATA / 'genre_novels_raw' / f'{work_id}.json'
        raw = json.loads(path.read_text(encoding='utf-8'))
        if work_id == 'xianxia-seven-swords':
            # The sampled 16/49/98/115/131/147 chapters are primarily historical
            # combat. Do not call ordinary wuxia "xianxia" merely because the book
            # also contains supernatural chapters. Keep the two reviewed chapters
            # in which demons, spells / flying swords actively affect the conflict.
            raw['chapters'] = [c for c in raw['chapters'] if c['title'].endswith(('/065', '/082'))]
        real[work_id] = prep.work_excerpts(work_id, raw)
    real_train = [row for wid in REAL_TRAIN for row in real[wid]]
    real_test = [row for wid in REAL_TEST for row in real[wid]]

    boundary = json.loads((DATA / 'boundary_corpus.json').read_text(encoding='utf-8'))
    by_id = {row['id']: row for row in boundary}
    missing = [s['id'] for s in SPECS if s['id'] not in by_id]
    if missing:
        raise RuntimeError(f'Not generated yet: {missing}')
    expected = {s['id']: s for s in SPECS}
    generated = []
    for row in boundary:
        spec = expected[row['id']]
        if row['label'] != spec['genre'] or row['split'] != spec['split']:
            raise ValueError(f"Label/split mismatch: {row['id']}")
        if row.get('review_status') != 'accepted':
            raise ValueError(f"Boundary row {row['id']} has not passed editorial review")
        generated.append({'id': row['id'], 'text': row['text'], 'label': row['label'],
                          'work_id': row['work_id'], 'domain': 'generated', 'split': row['split'],
                          'title': row['title'], 'group': row['group'], 'model': row['model'],
                          'author': f"项目生成器（{row['model']}）", 'year': row['created'][:4],
                          'rationale': spec['premise'], 'source_url': '',
                          'license': '本项目生成文本，非真实出版物',
                          'attribution': 'LongCat 原创生成；开发流程审阅，非用户人工标注',
                          'label_status': 'development_reviewed_not_human_confirmed',
                          'review_note': row.get('review_note', '')})
    gen_train = [r for r in generated if r['split'] == 'train']
    gen_test = [r for r in generated if r['split'] == 'test']

    # Check work and exact-text isolation across every current generated split.
    blocks = {'boundary_train': gen_train, 'boundary_test': gen_test}
    for name in ('calib_train', 'calib_cal', 'calib_test', 'calib_generated_cal',
                 'calib_generated_test', 'calib_generated_train'):
        rows = json.loads((DATA / f'{name}.json').read_text(encoding='utf-8'))
        blocks[name] = rows
    for name, rows in blocks.items():
        for wid in SOURCE_IDS:
            if any(r['work_id'] == wid for r in rows):
                raise ValueError(f'New real work leaked into pre-existing block {name}: {wid}')
    old_generated_works = {r['work_id'] for name, rows in blocks.items() if name.startswith('calib_') for r in rows}
    if old_generated_works & {r['work_id'] for r in generated}:
        raise ValueError('Boundary work_id overlaps the original generated corpus')
    old_texts = {r['text'].strip() for name, rows in blocks.items() if name.startswith('calib_') for r in rows}
    if old_texts & {r['text'].strip() for r in generated}:
        raise ValueError('Duplicate generated text across training/test blocks')
    large_eval = json.loads((DATA / 'large_model_eval.json').read_text(encoding='utf-8'))
    large_texts = {row[key].strip() for row in large_eval for key in ('base_body', 'blind_body', 'feedback_body') if row.get(key)}
    if large_texts & {r['text'].strip() for r in generated}:
        raise ValueError('The large-model holdout must not enter boundary training')

    write_json('boundary_real_train', real_train)
    write_json('boundary_real_test', real_test)
    write_json('boundary_generated_train', gen_train)
    write_json('boundary_generated_test', gen_test)
    old_train = json.loads((DATA / 'calib_generated_train.json').read_text(encoding='utf-8'))
    write_json('calib_boundary_train', old_train + gen_train + real_train)
    write_json('calib_boundary_generated_train', old_train + gen_train)
    # A deliberately stronger boundary weighting is an ablation candidate only;
    # acceptance is decided on the fixed test blocks, not on this training file.
    write_json('calib_boundary_train_g3', old_train + gen_train * 3 + real_train)

    sources = json.loads((DATA / 'genre_novels_sources.json').read_text(encoding='utf-8'))
    known = {w['work_id'] for w in sources['works']}
    added = []
    for work_id in SOURCE_IDS:
        if work_id in known:
            continue
        raw = json.loads((DATA / 'genre_novels_raw' / f'{work_id}.json').read_text(encoding='utf-8'))
        meta = raw['metadata']
        added.append({**meta, 'underlying_work_status': 'Historical public-domain text; source page notices control. Verify reuse requirements in the target jurisdiction.',
                      'root_url': raw['chapters'][0].get('url', '').rsplit('/', 1)[0],
                      'categories': raw.get('root_categories', []),
                      'pages': [{k: c.get(k, '') for k in ('title', 'url', 'revision_id', 'timestamp')} for c in raw['chapters']],
                      'license': raw.get('text_license', ''), 'attribution': raw.get('attribution', ''),
                      'changes': raw.get('selection', {}),
                      'boundary_split': 'train' if work_id in REAL_TRAIN else 'test'})
    manifest = {'policy': sources.get('source_policy', ''), 'license_url': sources.get('license_url', ''),
                'policy_url': sources.get('policy_url', ''), 'works': added,
                'note': 'Additional real works only; the original 21-work calibration assignment remains unchanged.'}
    (DATA / 'boundary_novels_sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {'original_split_unchanged': True, 'large_model_holdout_excluded': True,
              'real_train_works': REAL_TRAIN, 'real_test_works': REAL_TEST,
              'real_train': {'rows': len(real_train), 'genres': Counter(r['label'] for r in real_train)},
              'real_test': {'rows': len(real_test), 'genres': Counter(r['label'] for r in real_test)},
              'generated_train': {'rows': len(gen_train), 'genres': Counter(r['label'] for r in gen_train)},
              'generated_test': {'rows': len(gen_test), 'genres': Counter(r['label'] for r in gen_test)},
              'human_confirmation': False,
              'label_status': 'development_reviewed_not_human_confirmed'}
    (ROOT / 'reports' / 'boundary_data.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=dict), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2, default=dict))


if __name__ == '__main__':
    main()
