"""Download and prepare attributed Chinese public-domain novel excerpts.

The selected works are retrieved from pinned Wikisource page revisions. The
resulting excerpts keep their work, revision, license, and genre rationale so
the training and held-out split can be audited.
"""
import argparse
import html
import json
import random
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
RAW_DIR = DATA_DIR / 'genre_novels_raw'
API = 'https://zh.wikisource.org/w/api.php'
SEED = 42
CHUNK_SIZE = 500
TEXT_LICENSE = 'Wikisource works must be public domain or under a compatible free license; the page-specific notice controls. Public-domain transcription does not create a new copyright; most Wikisource user contributions are CC BY-SA 4.0/GFDL unless otherwise noted. This corpus records page categories, revisions, and the underlying-work status; verify the target jurisdiction.'

# Genre labels are an explicit editorial mapping of these older works into the
# application's four broad story categories. The rationale is recorded below.
WORKS = {
    'edu-love': {
        'title': '愛的教育', 'author': '愛德蒙多·德·亞米契斯', 'year': '1886; Chinese translation 1924',
        'genre': '校园', 'rationale': 'School novel told through a primary-school pupil diary.',
    },
    'campus-haibin': {
        'title': '海濱故人', 'author': '廬隱', 'year': '1923', 'genre': '校园',
        'rationale': 'Modern novel centered on university women students, campus life, and friendships.',
    },
    'campus-civilization-history': {
        'title': '文明小史', 'author': '李寶嘉', 'year': '1905', 'genre': '校园',
        'rationale': 'A late-Qing social novel rather than a modern campus novel; selected chapters 42–45 directly depict schools, students, and education reform, so this is an explicitly broad/adjacent campus label.',
    },
    'mystery-bao': {
        'title': '包公案', 'author': '佚名 / 傳統故事編纂', 'year': 'Ming dynasty', 'genre': '悬疑',
        'rationale': 'Public-domain gong’an case fiction centered on investigations and judgments.',
    },
    'mystery-hai': {
        'title': '海公案', 'author': '佚名', 'year': 'Qing dynasty', 'genre': '悬疑',
        'rationale': 'Public-domain gong’an case fiction centered on investigation and adjudication.',
    },
    'mystery-peng': {
        'title': '彭公案', 'author': '貪夢道人', 'year': '1891', 'genre': '悬疑',
        'rationale': 'Qing gong’an novel with case investigations and suspense.',
    },
    'mystery-di': {
        'title': '狄公傳', 'author': '不題撰人', 'year': 'Qing dynasty text', 'genre': '悬疑',
        'rationale': 'Traditional gong’an detective narrative; distinct from modern Judge Dee works.',
    },
    'scifi-electric-world': {
        'title': '電世界', 'author': '許指嚴', 'year': '1909', 'genre': '科幻',
        'rationale': 'Wikisource categorizes this early technological speculation novel as science fiction.',
    },
    'scifi-new-stone': {
        'title': '新石頭記', 'author': '吳趼人', 'year': '1905–1908', 'genre': '科幻',
        'rationale': 'Late-Qing science-fiction novel involving technology and an imagined future society.',
    },
    'scifi-new-era': {
        'title': '新紀元 (碧荷館主人)', 'author': '碧荷館主人', 'year': '1908', 'genre': '科幻',
        'rationale': 'Late-Qing science-fiction novel with speculative future technology and warfare.',
    },
    'xianxia-green-fields': {
        'title': '綠野仙蹤', 'author': '李百川', 'year': 'Qing dynasty', 'genre': '仙侠',
        'rationale': 'Cultivation and immortal-seeking fantasy; close to the modern xianxia label.',
    },
    'xianxia-gods': {
        'title': '封神演義', 'author': '許仲琳（傳）', 'year': 'Ming dynasty', 'genre': '仙侠',
        'rationale': 'Gods-and-immortals fantasy; a neighboring traditional subgenre mapped to broad xianxia.',
    },
    'xianxia-eastern-journey': {
        'title': '東遊記', 'author': '吳元泰（傳）', 'year': 'Ming dynasty', 'genre': '仙侠',
        'rationale': 'Immortal-quest narrative about the Eight Immortals; a neighboring traditional subgenre.',
    },
    'xianxia-three-suppressing-demons': {
        'title': '三遂平妖傳', 'author': '羅貫中（傳）', 'year': 'Ming dynasty', 'genre': '仙侠',
        'rationale': 'Traditional supernatural fantasy about magical conflicts; included at the broad genre boundary.',
    },
}


def request_json(session, params):
    for attempt in range(6):
        response = session.get(API, params=params, timeout=(15, 60))
        if response.status_code == 429 or response.status_code >= 500:
            delay = min(60, int(response.headers.get('Retry-After', 0) or (2 ** attempt)))
            time.sleep(delay)
            continue
        response.raise_for_status()
        result = response.json()
        if 'error' in result:
            raise RuntimeError(f"Wikisource API error: {result['error']}")
        return result
    raise RuntimeError('Wikisource API remained unavailable after retries.')


def get_pages(session, titles):
    result = {}
    for start in range(0, len(titles), 45):
        batch = titles[start:start + 45]
        payload = request_json(session, {
            'action': 'query', 'titles': '|'.join(batch), 'prop': 'info|categories|revisions',
            'inprop': 'url', 'cllimit': 'max', 'rvprop': 'ids|timestamp|content',
            'rvslots': 'main', 'format': 'json', 'formatversion': 2,
        })
        for page in payload.get('query', {}).get('pages', []):
            if 'missing' in page:
                continue
            revisions = page.get('revisions', [])
            if not revisions:
                continue
            revision = revisions[0]
            content = revision.get('slots', {}).get('main', {}).get('content', '')
            result[page['title']] = {
                'title': page['title'], 'page_id': page['pageid'], 'url': page.get('fullurl', ''),
                'revision_id': revision['revid'], 'timestamp': revision['timestamp'],
                'wikitext': content,
                'categories': [c['title'].removeprefix('Category:') for c in page.get('categories', [])],
            }
    return result


def get_existing_titles(session, titles):
    """Filter TOC links to pages that actually exist (Wikisource TOCs include redlinks)."""
    existing = []
    for start in range(0, len(titles), 45):
        payload = request_json(session, {
            'action': 'query', 'titles': '|'.join(titles[start:start + 45]),
            'prop': 'info', 'format': 'json', 'formatversion': 2,
        })
        existing.extend(page['title'] for page in payload.get('query', {}).get('pages', [])
                        if 'missing' not in page)
    return existing


def child_titles(page):
    title = page['title']
    found = []
    for target in re.findall(r'\[\[\s*([^\]|#]+)', page['wikitext']):
        target = target.strip()
        if target.startswith('/'):
            child = title + target
        elif target.startswith(title + '/'):
            child = target
        else:
            continue
        if child not in found:
            found.append(child)
    return found


def select_pages(work_id, root, available=None):
    candidates = available if available is not None else child_titles(root)
    if not candidates:
        return [root['title']]
    candidates.sort(key=lambda value: [int(x) if x.isdigit() else x.casefold()
                                       for x in re.split(r'(\d+)', value)])
    if work_id == 'campus-civilization-history':
        school_chapters = [title for title in candidates if re.search(r'第(?:四[二三四五]|42|43|44|45)回', title)]
        if school_chapters:
            return school_chapters
    count = min(4, len(candidates))
    if count == len(candidates):
        return candidates
    indices = sorted({round(i * (len(candidates) - 1) / (count - 1)) for i in range(count)})
    return [candidates[i] for i in indices]


def strip_templates(text):
    output = []
    i = 0
    while i < len(text):
        if text.startswith('{{', i):
            depth = 1
            i += 2
            while i < len(text) and depth:
                if text.startswith('{{', i):
                    depth += 1
                    i += 2
                elif text.startswith('}}', i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
        else:
            output.append(text[i])
            i += 1
    return ''.join(output)


def clean_wikitext(text):
    text = re.sub(r'<!--.*?-->', ' ', text, flags=re.S)
    text = re.sub(r'<ref\b[^>]*>.*?</ref\s*>', ' ', text, flags=re.I | re.S)
    text = re.sub(r'<ref\b[^>]*/\s*>|<references\b[^>]*/?>', ' ', text, flags=re.I)
    text = strip_templates(text)
    text = re.sub(r'\[\[(?:File|Image|Category):[^\]]*\]\]', ' ', text, flags=re.I)
    text = re.sub(r'\[\[[^\]|]+\|([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
    text = re.sub(r'\[(?:https?://\S+\s+)?([^\]]+)\]', r'\1', text)
    text = re.sub(r'</?(?:onlyinclude|includeonly|noinclude|poem|nowiki|small|big|center|div|span|br|p|i|b|sup|sub|blockquote|table|tr|td|th|ul|ol|li|hr)\b[^>]*>', '\n', text, flags=re.I)
    text = re.sub(r"'{2,5}", '', text)
    text = re.sub(r'(?m)^\s*(?:={1,6}\s*.*?\s*={1,6}|[|!{}]+)\s*$', '\n', text)
    text = re.sub(r'(?m)^\s*[*#:;]+\s*', '', text)
    text = html.unescape(text).replace('\ufeff', '')
    text = re.sub(r'[\t\r ]+', ' ', text)
    text = re.sub(r'\n[ \t]+', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def make_chunks(text, size=CHUNK_SIZE, minimum=240):
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n|\n', text) if p.strip()]
    result, current = [], ''
    for paragraph in paragraphs:
        if len(paragraph) > size:
            if current and len(current) >= minimum:
                result.append(current)
            current = ''
            for start in range(0, len(paragraph), size):
                part = paragraph[start:start + size].strip()
                if len(part) >= minimum:
                    result.append(part)
            continue
        if current and len(current) + len(paragraph) + 1 > size:
            if len(current) >= minimum:
                result.append(current)
            current = ''
        current = paragraph if not current else current + '\n' + paragraph
    if len(current) >= minimum:
        result.append(current)
    return result


def underlying_work_status(work_id, meta, categories):
    if work_id == 'edu-love':
        return ('Wikisource root categories include PD-old and PD-old-75-1923. The page states that the 1924 Chinese translation '
                'is public domain in the US and jurisdictions with a life-plus-75-year term or less.')
    if 'PD-old' in categories:
        return f"Wikisource source page is categorized PD-old (published {meta['year']}); check copyright rules in the target jurisdiction."
    if re.search(r'\b(?:18|19)\d{2}\b', meta['year']):
        return f"Published before 1930 ({meta['year']}); the US public-domain basis is the publication date. No explicit PD-old category was returned for the root page; verify the individual page notice and local law."
    return f"Historical {meta['year']} work; no explicit PD-old category was returned for the root page. Verify the page notice, exact edition, and target jurisdiction."


def download_corpus():
    session = requests.Session()
    session.headers['User-Agent'] = 'NovelGenreStudy/1.0 (attributed noncommercial educational corpus)'
    roots = [meta['title'] for meta in WORKS.values()]
    root_pages = get_pages(session, roots)
    missing = [title for title in roots if title not in root_pages]
    if missing:
        raise RuntimeError('Wikisource root pages not found: ' + ', '.join(missing))
    selected = {}
    for work_id, meta in WORKS.items():
        root = root_pages[meta['title']]
        candidates = child_titles(root)
        available = get_existing_titles(session, candidates)
        # TOC links can point at missing chapters; select only existing pages.
        selected[work_id] = select_pages(work_id, root, available)
    page_titles = list(dict.fromkeys(title for pages in selected.values() for title in pages))
    pages = get_pages(session, page_titles)
    missing = [title for title in page_titles if title not in pages]
    if missing:
        raise RuntimeError('Selected Wikisource chapter pages not found: ' + ', '.join(missing))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for work_id, chapter_titles in selected.items():
        raw = {
            'work_id': work_id, 'metadata': WORKS[work_id],
            'root_categories': root_pages[WORKS[work_id]['title']]['categories'],
            'chapters': [pages[title] for title in chapter_titles],
            'upstream': 'https://zh.wikisource.org/',
            'text_license': TEXT_LICENSE,
            'attribution': 'Wikisource contributors; see each source page and revision history',
        }
        (RAW_DIR / f'{work_id}.json').write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding='utf-8')
    return selected


def prepare(seed=SEED):
    demos = json.loads((DATA_DIR / 'demo.json').read_text(encoding='utf-8-sig'))
    train, test, source_index, work_splits = [], [], [], {}
    rng = random.Random(seed)
    work_ids_by_genre = {genre: [] for genre in ('校园', '悬疑', '科幻', '仙侠')}
    loaded = {}
    for work_id, meta in WORKS.items():
        path = RAW_DIR / f'{work_id}.json'
        if not path.exists():
            raise FileNotFoundError(f'Missing downloaded source: {path}. Run with --download first.')
        raw = json.loads(path.read_text(encoding='utf-8'))
        loaded[work_id] = raw
        work_ids_by_genre[meta['genre']].append(work_id)
    test_works = set()
    for genre, work_ids in work_ids_by_genre.items():
        shuffled = work_ids[:]
        rng.shuffle(shuffled)
        test_works.update(shuffled[:max(1, round(len(shuffled) * 0.25))])
    for work_id, meta in WORKS.items():
        raw = loaded[work_id]
        target = test if work_id in test_works else train
        work_splits[work_id] = 'test' if work_id in test_works else 'train'
        work_chunk_count = 0
        for chapter in raw['chapters']:
            text = clean_wikitext(chapter['wikitext'])
            for index, part in enumerate(make_chunks(text)):
                work_chunk_count += 1
                target.append({
                    'id': f'{work_id}-{chapter["revision_id"]}-{index:03d}',
                    'text': part, 'label': meta['genre'], 'work_id': work_id,
                    'title': meta['title'], 'author': meta['author'], 'year': meta['year'],
                    'source_url': chapter['url'], 'revision_id': chapter['revision_id'],
                    'revision_timestamp': chapter['timestamp'], 'source_categories': chapter['categories'],
                    'root_categories': raw['root_categories'],
                    'rationale': meta['rationale'],
                    'license': TEXT_LICENSE,
                    'underlying_work_status': underlying_work_status(work_id, meta, raw['root_categories']),
                    'attribution': f"{meta['author']}; Wikisource contributors; {chapter['url']} (revision {chapter['revision_id']})",
                    'changes': 'Selected up to four chapters per work (school-focused chapters for 文明小史); removed wiki templates, markup, and references; split into non-overlapping excerpts of about 500 characters.',
                })
        if work_chunk_count == 0:
            raise ValueError(f'No usable text excerpts found for {meta["title"]}; verify its selected source pages.')
        source_index.append({
            'work_id': work_id, **meta,
            'underlying_work_status': underlying_work_status(work_id, meta, raw['root_categories']),
            'root_url': f'https://zh.wikisource.org/wiki/{requests.utils.quote(meta["title"].replace(" ", "_"))}',
            'categories': raw['root_categories'], 'pages': [
                {'title': chapter['title'], 'url': chapter['url'], 'revision_id': chapter['revision_id'], 'timestamp': chapter['timestamp']}
                for chapter in raw['chapters']
            ],
        'license': TEXT_LICENSE, 'attribution': raw['attribution'],
        'changes': 'Selected up to four chapters per work (school-focused chapters for 文明小史); removed wiki templates, markup, and references; split into non-overlapping excerpts of about 500 characters.',
        })
    for index, row in enumerate(demos):
        train.append({
            **row, 'id': f'demo-{index:03d}', 'work_id': f'demo-original-{index:03d}',
            'title': '项目原创演示样本', 'author': '项目原创', 'year': '',
            'source_url': '', 'revision_id': '', 'license': 'Project-original demo text',
            'attribution': 'Created for this project', 'rationale': 'Short project-authored seed example.',
        })
    if not train or not test:
        raise ValueError('The grouped novel split produced an empty partition.')
    if {row['label'] for row in train} != set(work_ids_by_genre) or {row['label'] for row in test} != set(work_ids_by_genre):
        raise ValueError('Each genre must occur in train and test. Add another source work.')
    source_works_train = {row['work_id'] for row in train if not row['work_id'].startswith('demo-original-')}
    source_works_test = {row['work_id'] for row in test}
    if source_works_train & source_works_test:
        raise ValueError('Work leakage detected between novel train and test splits.')
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / 'genre_novels_train.json').write_text(json.dumps(train, ensure_ascii=False, indent=2), encoding='utf-8')
    (DATA_DIR / 'genre_novels_test.json').write_text(json.dumps(test, ensure_ascii=False, indent=2), encoding='utf-8')
    (DATA_DIR / 'genre_novels.json').write_text(json.dumps(train + test, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {
        'source': 'zh.wikisource.org', 'license': 'Wikisource works must be public domain or under a compatible free license; each page notice controls. Public-domain transcription does not create a new copyright; most Wikisource user contributions are CC BY-SA 4.0/GFDL unless otherwise noted. See per-work page categories, revisions, and jurisdiction caveats in genre_novels_sources.json.',
        'seed': seed, 'split': 'grouped by complete source work; project demo rows stay in training',
        'chunk_chars_target': CHUNK_SIZE, 'train_count_including_demo': len(train),
        'train_real_novel_count': sum(not r['work_id'].startswith('demo-original-') for r in train),
        'test_real_novel_count': len(test), 'test_count': len(test),
        'train_average_chars_including_demo': round(sum(len(r['text']) for r in train) / len(train), 1),
        'train_average_chars_real_novels': round(sum(len(r['text']) for r in train if not r['work_id'].startswith('demo-original-')) / sum(not r['work_id'].startswith('demo-original-') for r in train), 1),
        'test_average_chars': round(sum(len(r['text']) for r in test) / len(test), 1),
        'train_work_ids': sorted(source_works_train), 'test_work_ids': sorted(source_works_test),
        'work_splits': work_splits,
        'genre_counts': {genre: {
            'train_samples': sum(r['label'] == genre for r in train),
            'test_samples': sum(r['label'] == genre for r in test),
            'train_works': [wid for wid, split in work_splits.items() if split == 'train' and WORKS[wid]['genre'] == genre],
            'test_works': [wid for wid, split in work_splits.items() if split == 'test' and WORKS[wid]['genre'] == genre],
        } for genre in work_ids_by_genre},
        'notes': [
            'Genre mapping follows the included works and their plot focus, with broad neighboring categories noted in each rationale.',
            'Accuracy is an exploratory estimate because genre labels are broad editorial mappings; campus has a deliberately adjacent classic work and xianxia includes traditional gods-and-immortals fantasy.',
            'The 32 project-original short examples are retained in training and are not counted as real novel excerpts.',
        ],
    }
    (ROOT / 'reports' / 'genre_novels_split.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (DATA_DIR / 'genre_novels_sources.json').write_text(json.dumps({
        'works': source_index,
        'source_policy': 'Wikisource policy allows public-domain or compatible free-licensed works; the source page license tag controls. Its reuse guidance states that transcription does not create a new copyright for public-domain works. Most user contributions default to CC BY-SA 4.0/GFDL unless noted. Verify each page and target jurisdiction. The 愛的教育 translation notice is limited to the US and life-plus-75-or-less jurisdictions.',
        'license_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
        'policy_url': 'https://en.wikisource.org/wiki/Wikisource:Copyright_policy',
        'upstream_changes': 'Selected chapters, removed wiki markup and references, then split into excerpts.',
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    notice = (
        '# Chinese novel excerpts for the four-genre classifier\n\n'
        'The selected works are linked in `../genre_novels_sources.json`, with authors, page revisions, and the genre-mapping rationale. '
        'Wikisource hosts public-domain works and compatible free-licensed works; the source page notice controls. Its reuse guidance states that transcription does not add a new copyright to public-domain works, and most user contributions are CC BY-SA 4.0/GFDL unless otherwise noted. Attribution and page revision details are retained here. '
        'The 愛的教育 translation page limits its public-domain notice to the US and jurisdictions with a life-plus-75-year term or less; check the recorded notice before reuse elsewhere.\n\n'
        'Changes made here: selected up to four chapters per work, removed wiki templates, markup, and references, and split the text '
        'into non-overlapping excerpts of about 500 characters. Attribution and license information travel with each excerpt.\n'
    )
    (DATA_DIR / 'licensed_sources' / 'GENRE_NOVELS_NOTICE.md').write_text(notice, encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true', help='Fetch pinned current revisions from Wikisource.')
    parser.add_argument('--prepare-only', action='store_true', help='Build splits from the retained raw revision archive.')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    if args.download or not args.prepare_only:
        selected = download_corpus()
        print(json.dumps({'downloaded_work_count': len(selected), 'selected_pages': selected}, ensure_ascii=False, indent=2))
    print(json.dumps(prepare(args.seed), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
