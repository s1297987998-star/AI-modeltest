"""Download additional attributed public-domain works for the four-genre corpus.

The existing 14 works only support a single held-out work per genre, which is too
small to split three ways (train / calibration / test). This script adds works to
`data/genre_novels_raw/` using the same archive schema as
`prepare_genre_corpus.py`, so the split builder can treat old and new works alike.

Usage (from E:\\modeltest):
    .\\.venv\\Scripts\\python.exe expand_genre_corpus.py --probe
    .\\.venv\\Scripts\\python.exe expand_genre_corpus.py --download
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

from prepare_genre_corpus import TEXT_LICENSE, child_titles, clean_wikitext

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'data' / 'genre_novels_raw'
API = 'https://zh.wikisource.org/w/api.php'
HEADERS = {'User-Agent': 'NovelGenreStudy/1.0 (attributed noncommercial educational corpus)'}
PROXY_URL = os.getenv('WIKISOURCE_PROXY', 'http://127.0.0.1:7890')
CHAPTER_TARGET = 3          # chapters kept per work
CHAR_LIMIT = 26000          # cleaned characters kept per work, keeps works comparable

# Added works. Genre labels are the same broad editorial mapping used before; the
# rationale column records why each work was placed in its category.
NEW_WORKS = {
    'campus-zhaoziji': {
        'title': '趙子曰', 'author': '老舍', 'year': '1927', 'genre': '校园',
        'rationale': 'Novel about Beijing university students, rented student housing, and campus-adjacent life in the 1920s.',
    },
    'campus-laozhang': {
        'title': '老張的哲學', 'author': '老舍', 'year': '1928', 'genre': '校园',
        'rationale': 'Small-town school setting: teachers, pupils, and school finances drive the plot.',
    },
    'scifi-moon-journey': {
        'title': '月界旅行', 'author': '儒勒·凡爾納著，魯迅譯', 'year': '1903', 'genre': '科幻',
        'rationale': 'Early Chinese translation of a Verne lunar-voyage novel: explicit technological speculation.',
    },
    'mystery-shi-gong-an': {
        'title': '施公案', 'author': '佚名', 'year': 'Qing dynasty', 'genre': '悬疑',
        'rationale': 'Gong’an case fiction: investigation, interrogation, and adjudication of criminal cases.',
    },
    'mystery-nine-lives': {
        'title': '九命奇冤', 'author': '吳趼人', 'year': '1903', 'genre': '悬疑',
        'rationale': 'Late-Qing detective novel built around a mass murder, evidence, and the unraveling of a false accusation.',
    },
    'xianxia-journey-west': {
        'title': '西遊記', 'author': '吳承恩', 'year': 'Ming dynasty', 'genre': '仙侠',
        'rationale': 'Immortals, demons, and supernatural powers; the canonical neighbouring text for the xianxia label.',
    },
    'mystery-bao-gong-an': {
        'title': '包公案', 'author': '安遇時等', 'year': 'Ming dynasty', 'genre': '悬疑',
        'rationale': 'Classic Chinese case fiction centred on crimes, conflicting evidence, interrogation and the discovery of truth.',
    },
    'xianxia-five-flowers': {
        'title': '仙俠五花劍', 'author': '海上劍痴', 'year': 'Qing dynasty', 'genre': '仙侠',
        'rationale': 'Explicit xianxia novel with sword immortals, magical weapons, masters, disciples and supernatural combat.',
    },
    'xianxia-flying-sword': {
        'title': '飛劍記', 'author': '鄧志謨', 'year': 'Ming dynasty', 'genre': '仙侠',
        'rationale': 'Taoist cultivation, the immortal Lü Dongbin, flying swords, demons and karmic trials.',
    },
    'xianxia-seven-swords': {
        'title': '七劍十三俠', 'author': '唐芸洲', 'year': 'Qing dynasty', 'genre': '仙侠',
        'rationale': 'Sword-hero fantasy combining masters and disciples with sword flight, magical techniques and supernatural contests.',
    },
    'xianxia-investiture-gods': {
        'title': '封神演義', 'author': '許仲琳（題）', 'year': 'Ming dynasty', 'genre': '仙侠',
        'rationale': 'Immortals, cultivation sects, magical treasures and divine warfare; a diverse supernatural xianxia-adjacent training source.',
    },
    'xianxia-mirror-flowers': {
        'title': '鏡花緣', 'author': '李汝珍', 'year': 'Qing dynasty', 'genre': '仙侠',
        'rationale': 'Immortal-framed fantasy voyage with supernatural flora, realms, and celestial beings.',
    },
}


def proxies():
    return {'http': PROXY_URL, 'https': PROXY_URL}


def request_json(params, attempts=6):
    last = None
    for attempt in range(attempts):
        try:
            response = requests.get(API, params=params, headers=HEADERS, proxies=proxies(), timeout=(15, 90))
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 + attempt * 2)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(min(60, 5 * (attempt + 1)))
            last = f'HTTP {response.status_code}'
            continue
        response.raise_for_status()
        payload = response.json()
        if 'error' in payload:
            raise RuntimeError(f"Wikisource API error: {payload['error']}")
        return payload
    raise RuntimeError(f'Wikisource API unavailable after retries: {last}')


def get_pages(titles):
    result = {}
    for start in range(0, len(titles), 20):
        batch = titles[start:start + 20]
        payload = request_json({
            'action': 'query', 'titles': '|'.join(batch), 'prop': 'info|categories|revisions',
            'inprop': 'url', 'cllimit': 'max', 'rvprop': 'ids|timestamp|content|size',
            'rvslots': 'main', 'format': 'json', 'formatversion': 2, 'redirects': 1,
        })
        for page in payload.get('query', {}).get('pages', []):
            if 'missing' in page:
                continue
            revisions = page.get('revisions', [])
            if not revisions:
                continue
            revision = revisions[0]
            result[page['title']] = {
                'title': page['title'], 'page_id': page.get('pageid'), 'url': page.get('fullurl', ''),
                'revision_id': revision['revid'], 'timestamp': revision['timestamp'],
                'size': revision.get('size', 0),
                'wikitext': revision.get('slots', {}).get('main', {}).get('content', ''),
                'categories': [c['title'].removeprefix('Category:') for c in page.get('categories', [])],
            }
        time.sleep(1.0)
    return result


META_PAGE = re.compile(r'(附記|附錄|附錄|序|辨言|目錄|前言|跋|後記|凡例|緣起|題詞|插圖|校勘)')


def sort_title(title):
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r'(\d+)', title)]


def pick_chapters(children, limit=CHAPTER_TARGET):
    """Drop front/back matter and spread picks across the book instead of the opening chapters only."""
    usable = [title for title in children if not META_PAGE.search(title.rsplit('/', 1)[-1])]
    ordered = sorted(usable, key=sort_title)
    if len(ordered) <= limit:
        return ordered
    indices = sorted({round(i * (len(ordered) - 1) / (limit - 1)) for i in range(limit)})
    return [ordered[i] for i in indices]


def probe():
    roots = [meta['title'] for meta in NEW_WORKS.values()]
    pages = get_pages(roots)
    for work_id, meta in NEW_WORKS.items():
        root = pages.get(meta['title'])
        if not root:
            print(f'{work_id:34s} MISSING root {meta["title"]}')
            continue
        children = [t for t in child_titles(root) if t != root['title']]
        print(f'{work_id:34s} root_size={root["size"]:7d} children={len(children):3d} '
              f'picked={pick_chapters(children)[:3]}')
        time.sleep(1.0)


def download(work_ids=None, chapter_target=CHAPTER_TARGET, char_limit=CHAR_LIMIT):
    selected = dict(NEW_WORKS)
    if work_ids:
        unknown = set(work_ids) - set(NEW_WORKS)
        if unknown:
            raise ValueError(f'Unknown works: {sorted(unknown)}')
        selected = {wid: NEW_WORKS[wid] for wid in work_ids}
    roots = [meta['title'] for meta in selected.values()]
    root_pages = get_pages(roots)
    missing = [t for t in roots if t not in root_pages]
    if missing:
        raise RuntimeError('Missing root pages: ' + ', '.join(missing))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for work_id, meta in selected.items():
        root = root_pages[meta['title']]
        children = [t for t in child_titles(root) if t != root['title']]
        if not children:
            raise RuntimeError(f'No chapter subpages found for {meta["title"]}; refusing to treat the TOC page as a work.')
        candidates = pick_chapters(children, limit=chapter_target * 2)
        # Chapter pages that are redlinks or stubs are dropped by the size check below.
        chapter_pages = get_pages(candidates)
        kept, char_total, skipped = [], 0, []
        for title in candidates:
            if len(kept) >= chapter_target and char_total >= char_limit // 2:
                break
            page = chapter_pages.get(title)
            if not page:
                skipped.append(f'{title} (missing)')
                continue
            cleaned = clean_wikitext(page['wikitext'])
            if len(cleaned) < 350:
                skipped.append(f'{title} ({len(cleaned)} chars)')
                continue
            if char_total + len(cleaned) > char_limit and kept:
                skipped.append(f'{title} (char budget)')
                continue
            kept.append(page)
            char_total += len(cleaned)
        if not kept:
            raise RuntimeError(f'No usable chapter page for {meta["title"]}')
        raw = {
            'work_id': work_id, 'metadata': meta, 'root_categories': root['categories'],
            'chapters': kept, 'upstream': 'https://zh.wikisource.org/',
            'text_license': TEXT_LICENSE,
            'attribution': 'Wikisource contributors; see each source page and revision history',
            'selection': {'chapter_target': chapter_target, 'char_limit': char_limit,
                          'skipped_pages': skipped, 'child_page_count': len(children)},
        }
        (RAW_DIR / f'{work_id}.json').write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding='utf-8')
        summary[work_id] = {'title': meta['title'], 'genre': meta['genre'], 'kept_chapters': len(kept),
                            'cleaned_chars': char_total, 'skipped': skipped}
        print(json.dumps(summary[work_id], ensure_ascii=False), flush=True)
        time.sleep(1.0)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true', help='List root pages and chapter counts only.')
    parser.add_argument('--download', action='store_true', help='Fetch and archive the new works.')
    parser.add_argument('--works', default='', help='comma-separated NEW_WORKS ids; default: all')
    parser.add_argument('--chapter-target', type=int, default=CHAPTER_TARGET,
                        help='chapters per work (4–6 useful for a more diverse corpus)')
    parser.add_argument('--char-limit', type=int, default=CHAR_LIMIT,
                        help='maximum cleaned characters kept per work')
    args = parser.parse_args()
    if not (args.probe or args.download):
        parser.error('choose --probe or --download')
    if args.probe:
        probe()
    if args.download:
        ids = [x.strip() for x in args.works.split(',') if x.strip()] or None
        print(json.dumps(download(ids, args.chapter_target, args.char_limit), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()