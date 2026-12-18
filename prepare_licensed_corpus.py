"""Build a reproducible, work-grouped corpus from Dushu's licensed texts.

The preferred source is a pinned HenryYHong/dushu checkout.  The selected raw
files are also kept in ``data/licensed_raw`` so the dataset can be rebuilt
without retaining a second checkout in the application tree.
"""
import argparse
import json
import random
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'data' / 'licensed_raw'
DEFAULT_SOURCE = ROOT / '.cache' / 'dushu' / 'tests' / 'corpus' / 'zh' / 'public-domain'

SOURCE_REPO = 'https://github.com/HenryYHong/dushu'
SOURCE_COMMIT = '2b0bffa409f3b038d877f548649051a4ef41db9f'
WORK_STATUS = 'Underlying literary work is public domain in the United States; verify other jurisdictions separately'
TEXT_LICENSE = 'Underlying work: US public domain; copyrightable Wikisource contributions: CC BY-SA 4.0 under Wikisource policy'
CHANGES = 'Selected from the upstream public-domain folder; normalized line endings and blank lines, then split into excerpts of at most 900 characters.'

# Fiction works only.  The labels are the source corpus' own coarse genres,
# retained verbatim instead of inventing labels for the application's four genres.
WORKS = {
    'luxun-zhufu': {'file': 'luxun-zhufu.txt', 'title': '祝福', 'author': '魯迅', 'year': '1924', 'genre': '1920s-fiction', 'url': 'https://zh.wikisource.org/wiki/%E7%A5%9D%E7%A6%8F'},
    'luxun-shangshi': {'file': 'luxun-shangshi.txt', 'title': '傷逝', 'author': '魯迅', 'year': '1925', 'genre': '1920s-fiction', 'url': 'https://zh.wikisource.org/wiki/%E5%82%B7%E9%80%9D_(%E9%AD%AF%E8%BF%85)'},
    'luxun-a-q-zhengzhuan': {'file': 'luxun-a-q-zhengzhuan.txt', 'title': '阿Q正傳', 'author': '魯迅', 'year': '1921–22', 'genre': '1920s-fiction', 'url': 'https://zh.wikisource.org/wiki/%E9%98%BFQ%E6%AD%A3%E5%82%B3'},
    'yudafu-chenlun': {'file': 'yudafu-chenlun.txt', 'title': '沉淪', 'author': '郁達夫', 'year': '1921', 'genre': '1920s-fiction', 'url': 'https://zh.wikisource.org/wiki/%E6%B2%89%E6%B7%AA_(%E9%83%81%E9%81%94%E5%A4%AB)'},
    'luyin-haibin-guren': {'file': 'luyin-haibin-guren.txt', 'title': '海濱故人', 'author': '廬隱', 'year': '1923', 'genre': '1920s-fiction', 'url': 'https://zh.wikisource.org/wiki/%E6%B5%B7%E6%BF%B1%E6%95%85%E4%BA%BA'},
    'xudishan-mingmingniao': {'file': 'xudishan-mingmingniao.txt', 'title': '命命鳥', 'author': '許地山', 'year': '1921', 'genre': '1920s-fiction', 'url': 'https://zh.wikisource.org/wiki/%E5%91%BD%E5%91%BD%E9%B3%A5'},
    'laoshe-laozhang-de-zhexue': {'file': 'laoshe-laozhang-de-zhexue.txt', 'title': '老張的哲學', 'author': '老舍', 'year': '1926', 'genre': '1920s-fiction', 'url': 'https://zh.wikisource.org/wiki/%E8%80%81%E5%BC%B5%E7%9A%84%E5%93%B2%E5%AD%B8'},
    'rulin-waishi': {'file': 'rulin-waishi.txt', 'title': '儒林外史（第二–三回）', 'author': '吳敬梓', 'year': 'c. 1750', 'genre': 'qing-novel', 'url': 'https://zh.wikisource.org/wiki/%E5%84%92%E6%9E%97%E5%A4%96%E5%8F%B2/%E7%AC%AC02%E5%9B%9E'},
    'laocan-youji': {'file': 'laocan-youji.txt', 'title': '老殘遊記（第一–二回）', 'author': '劉鶚', 'year': '1903–07', 'genre': 'qing-novel', 'url': 'https://zh.wikisource.org/wiki/%E8%80%81%E6%AE%98%E9%81%8A%E8%A8%98/%E7%AC%AC01%E5%9B%9E'},
    'jinghuayuan': {'file': 'jinghuayuan.txt', 'title': '鏡花緣（第十一–十二回）', 'author': '李汝珍', 'year': '1818–28', 'genre': 'qing-novel', 'url': 'https://zh.wikisource.org/wiki/%E9%8F%A1%E8%8A%B1%E7%B7%A3/%E7%AC%AC011%E5%9B%9E'},
    'guanchang-xianxingji': {'file': 'guanchang-xianxingji.txt', 'title': '官場現形記（第一–二回）', 'author': '李寶嘉', 'year': '1903–05', 'genre': 'qing-novel', 'url': 'https://zh.wikisource.org/wiki/%E5%AE%98%E5%A0%B4%E7%8F%BE%E5%BD%A2%E8%A8%98/01'},
    'ernv-yingxiongzhuan': {'file': 'ernv-yingxiongzhuan.txt', 'title': '兒女英雄傳（第四–五回）', 'author': '文康', 'year': '1878', 'genre': 'qing-novel', 'url': 'https://zh.wikisource.org/wiki/%E5%85%92%E5%A5%B3%E8%8B%B1%E9%9B%84%E5%82%B3/%E7%AC%AC%E5%9B%9B%E回'},
}


def clean(text):
    text = text.replace('\ufeff', '').replace('\r\n', '\n').replace('\r', '\n')
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def chunks(text, size=900):
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    result, current = [], ''
    for paragraph in paragraphs:
        if len(paragraph) > size:
            if current:
                if len(current) >= 250:
                    result.append(current)
                current = ''
            for start in range(0, len(paragraph), size):
                part = paragraph[start:start + size]
                if len(part) >= 250:
                    result.append(part)
            continue
        if current and len(current) + len(paragraph) + 1 > size:
            if len(current) >= 250:
                result.append(current)
            current = ''
        current = paragraph if not current else current + '\n' + paragraph
    if len(current) >= 250:
        result.append(current)
    return result


def copy_if_needed(src, dest):
    """Copy a source file unless source and destination are the same file."""
    src = Path(src).resolve()
    dest = Path(dest).resolve()
    if src != dest:
        shutil.copyfile(src, dest)


def source_document(source_dir, name):
    """Find provenance documents in a checkout, or use retained local copies."""
    candidates = [
        Path(source_dir).parent / name,
        ROOT / 'data' / 'licensed_sources' / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def build(source_dir=DEFAULT_SOURCE, seed=42):
    source_dir = Path(source_dir)
    if not source_dir.exists():
        if RAW_DIR.exists():
            source_dir = RAW_DIR
        else:
            raise FileNotFoundError(f'Source directory does not exist: {source_dir}')
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    missing = []
    for work_id, meta in WORKS.items():
        src = source_dir / meta['file']
        if not src.exists():
            missing.append(str(src))
            continue
        raw = clean(src.read_text(encoding='utf-8-sig'))
        dest = RAW_DIR / meta['file']
        copy_if_needed(src, dest)
        for index, text in enumerate(chunks(raw)):
            rows.append({
                'id': f'{work_id}-{index:04d}', 'text': text, 'work_id': work_id,
                'title': meta['title'], 'author': meta['author'], 'year': meta['year'],
                'genre': meta['genre'], 'source_url': meta['url'],
                'attribution': 'Wikisource contributors; see the page history at source_url',
                'license': TEXT_LICENSE,
                'text_license': TEXT_LICENSE, 'underlying_work_status': WORK_STATUS,
                'changes': CHANGES,
                'source_repo': SOURCE_REPO, 'source_commit': SOURCE_COMMIT,
                'source_file': f'data/licensed_raw/{meta["file"]}',
            })
    if missing:
        raise FileNotFoundError('Missing source files:\n' + '\n'.join(missing))
    rng = random.Random(seed)
    by_genre = {}
    for work_id, meta in WORKS.items():
        by_genre.setdefault(meta['genre'], []).append(work_id)
    test_works = set()
    for genre, work_ids in by_genre.items():
        shuffled = work_ids[:]
        rng.shuffle(shuffled)
        test_works.update(shuffled[:max(1, round(len(shuffled) * 0.25))])
    for row in rows:
        row['split'] = 'test' if row['work_id'] in test_works else 'train'
    train = [r for r in rows if r['split'] == 'train']
    test = [r for r in rows if r['split'] == 'test']
    out = ROOT / 'data'
    (out / 'licensed_novels.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'licensed_novels_train.json').write_text(json.dumps(train, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'licensed_novels_test.json').write_text(json.dumps(test, ensure_ascii=False, indent=2), encoding='utf-8')
    sources = {'source_repo': SOURCE_REPO, 'source_commit': SOURCE_COMMIT, 'source_index': 'https://github.com/HenryYHong/dushu/blob/main/tests/corpus/zh/INDEX.md', 'upstream_license_note': 'https://github.com/HenryYHong/dushu/blob/main/tests/corpus/zh/LICENSES.md', 'wikisource_policy': 'https://en.wikisource.org/wiki/Wikisource:Copyright_policy', 'cc_by_sa_license': 'https://creativecommons.org/licenses/by-sa/4.0/', 'license': TEXT_LICENSE, 'text_license': TEXT_LICENSE, 'underlying_work_status': WORK_STATUS, 'attribution': 'Wikisource contributors; source page URLs and authors are recorded per work, and each page links to its revision history.', 'changes': CHANGES, 'works': WORKS}
    (out / 'licensed_novels_sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding='utf-8')
    source_zh = source_dir.parent
    attribution_dir = out / 'licensed_sources'
    attribution_dir.mkdir(parents=True, exist_ok=True)
    source_docs = (
        (source_document(source_dir, 'INDEX.md'), 'INDEX.md'),
        (source_document(source_dir, 'LICENSES.md'), 'LICENSES.md'),
        (source_dir / 'README.md' if (source_dir / 'README.md').exists() else source_document(source_dir, 'public-domain-README.md'), 'public-domain-README.md'),
    )
    for source_doc, dest_name in source_docs:
        if source_doc and source_doc.exists():
            copy_if_needed(source_doc, attribution_dir / dest_name)
    notice = (
        '# Licensed Chinese novel excerpts\n\n'
        'Source: Wikisource pages listed in `../licensed_novels_sources.json`, retrieved through the pinned '
        'HenryYHong/dushu corpus snapshot. Dushu identifies the underlying literary works as public domain in the United States. '
        'Wikisource contributor transcription text is reused under CC BY-SA 4.0; attribution is to the named authors and Wikisource '
        'contributors, with each source page and its revision history recorded in the dataset. The policy reference is '
        '`https://en.wikisource.org/wiki/Wikisource:Copyright_policy`; the license text is '
        '`https://creativecommons.org/licenses/by-sa/4.0/`.\n\n'
        'Changes: selected works from the upstream `public-domain/` folder, normalized line endings and blank lines, and split text '
        'into excerpts of at most 900 characters. Excerpts and dataset rows are provided under CC BY-SA 4.0. The U.S. public-domain '
        'status of the underlying literary works does not determine copyright status in every jurisdiction.\n'
    )
    (attribution_dir / 'NOTICE.md').write_text(notice, encoding='utf-8')
    report = {'source': SOURCE_REPO, 'source_commit': SOURCE_COMMIT, 'text_license': TEXT_LICENSE, 'underlying_work_status': WORK_STATUS, 'attribution': 'Wikisource contributors; source page and revision history are recorded per work.', 'seed': seed, 'split': 'grouped by work_id', 'train_count': len(train), 'test_count': len(test), 'train_work_ids': sorted({r['work_id'] for r in train}), 'test_work_ids': sorted({r['work_id'] for r in test}), 'genre_counts': {g: {'train_works': sorted({r['work_id'] for r in train if r['genre'] == g}), 'test_works': sorted({r['work_id'] for r in test if r['genre'] == g})} for g in by_genre}}
    (ROOT / 'reports' / 'licensed_dataset_split.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', default=str(DEFAULT_SOURCE))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(build(args.source_dir, args.seed), ensure_ascii=False, indent=2))
