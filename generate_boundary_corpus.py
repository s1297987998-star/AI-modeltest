"""Generate the new boundary corpus once; the test partition is never trained on.

Usage:
  .venv/Scripts/python.exe generate_boundary_corpus.py --workers 4
  .venv/Scripts/python.exe generate_boundary_corpus.py --review-only

No evaluation result is used to select or rewrite individual test outputs. Bad
outputs are regenerated only for mechanical validity (length / wrong story /
meta commentary), before any classifier sees the text.
"""
import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

import core
from boundary_training_specs import SPECS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'boundary_corpus.json'
MODEL = 'LongCat-2.5'
TARGET = 1200
KEY = core.configured_api_key()


def build_prompt(spec):
    context = f"作品：{spec['title']}\n题材：{spec['genre']}\n设定：{spec['premise']}\n风格：{spec['style']}"
    outline = ('一、人物卡\n按创作设定中的人物身份、目标、性格、关系与行为边界展开。\n'
               f"二、五章大纲\n第一章：{spec['chapter']}\n"
               '第二章至第五章：围绕本章建立的核心冲突持续推进，每章有具体行动和后果。')
    base = core.build_chapter_prompt(context, outline, '', '', f"第一章：{spec['chapter']}",
                                     '用具体行动推进', genre=spec['genre'])
    if spec['group'] == 'campus_mystery':
        extra = ('本章必须完整推进一次调查：发现具体异常，取得至少两件可核对的线索，'
                 '通过比较时间、物件、记录或证词形成一个有依据的阶段判断，并以新的调查后果结束。'
                 '学校只提供人物身份与行动空间；不得把社团活动、友情、考试压力或师生成长写成主要冲突，'
                 '不要只渲染诡异气氛而没有证据和推理。')
    elif spec['group'] == 'campus_control':
        extra = ('本章写日常校园中的具体互动、选择和情绪变化，让人物关系或自我认识有可见进展。'
                 '不设置凶案、失窃、身份谜团、秘密调查、证据链或侦探行为，避免为了戏剧冲突加入悬疑元素。'
                 '物件拿错等问题应通过公开沟通或误会澄清处理，不能留下匿名威胁、异常记录或待查线索；'
                 '结尾落在人物的新选择、相互理解或共同行动上，不得用“事情没那么简单”式悬念收尾。')
    else:
        extra = ('本章至少让法术、修炼、灵物、神祇、妖族或因果规则实际参与并改变行动结果，'
                 '展示其规则和代价，不以现实科技解释超自然现象。即使故事在现代或学校，'
                 '修行与超自然冲突也必须持续推动情节，不能只出现几个名词后转为普通日常或纯刑侦。')
    return base + '\n\n【本章写作边界】\n' + extra


def generate(spec):
    last_error = ''
    for attempt in range(4):
        try:
            started = time.time()
            body, notice = core.generate_chapter(KEY, MODEL, build_prompt(spec), TARGET)
            return {**spec, 'work_id': 'boundary-' + spec['id'], 'label': spec['genre'],
                    'text': body.strip(), 'prompt': build_prompt(spec), 'model': MODEL,
                    'target_chars': TARGET, 'chars': core.text_length(body), 'notice': notice,
                    'generation_seconds': round(time.time() - started, 2),
                    'source': 'LongCat-2.5 original output for this boundary experiment',
                    'review_status': 'pending', 'created': time.strftime('%Y-%m-%d %H:%M:%S')}
        except Exception as exc:
            last_error = str(exc)
            time.sleep(4 + 4 * attempt)
    raise RuntimeError(f"{spec['id']}: {last_error}")


def save(rows):
    ordered = sorted(rows.values(), key=lambda row: row['id'])
    DATA.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--review-only', action='store_true')
    parser.add_argument('--retry-ids', default='', help='comma-separated ids rejected by editorial review')
    args = parser.parse_args()
    rows = {}
    if DATA.exists():
        rows = {r['id']: r for r in json.loads(DATA.read_text(encoding='utf-8'))}
    if not args.review_only:
        if not KEY:
            raise RuntimeError('Missing configured API key')
        pending = [spec for spec in SPECS if not rows.get(spec['id'], {}).get('text')]
        retry_ids = {x.strip() for x in args.retry_ids.split(',') if x.strip()}
        unknown = retry_ids - {spec['id'] for spec in SPECS}
        if unknown:
            raise ValueError(f'Unknown retry ids: {sorted(unknown)}')
        pending = [spec for spec in SPECS if spec['id'] in retry_ids or not rows.get(spec['id'], {}).get('text')]
        with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            jobs = {pool.submit(generate, spec): spec for spec in pending}
            done = 0
            for future in cf.as_completed(jobs):
                spec = jobs[future]
                done += 1
                try:
                    row = future.result()
                except Exception as exc:
                    print(f'FAIL {spec["id"]}: {exc}', flush=True)
                    continue
                # Reject empty/meta/truncated material before storing the candidate.
                if row['chars'] < 1000:
                    print(f'SHORT {spec["id"]}: {row["chars"]}', flush=True)
                    continue
                rows[row['id']] = row
                save(rows)
                print(f'done {row["id"]} ({done}/{len(pending)}) {row["chars"]} chars '
                      f'{row["generation_seconds"]}s', flush=True)
    save(rows)
    complete = [rows[s['id']] for s in SPECS if s['id'] in rows and rows[s['id']].get('text')]
    print(json.dumps({'expected': len(SPECS), 'complete': len(complete),
                      'train': sum(r['split'] == 'train' for r in complete),
                      'test': sum(r['split'] == 'test' for r in complete),
                      'chars_min': min((r['chars'] for r in complete), default=0),
                      'chars_max': max((r['chars'] for r in complete), default=0),
                      'pending_review': sum(r['review_status'] == 'pending' for r in complete)},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
