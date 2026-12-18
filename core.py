from pathlib import Path
import json, os, sqlite3
import requests
import numpy as np
ROOT = Path(__file__).resolve().parent
GENRES = ['校园', '悬疑', '科幻', '仙侠']
# The creative tab uses an equal-weight three-seed RBT3 ensemble. Members were
# continued from the old domain model with full-coverage, class-balanced boundary
# training. The experiment tab exposes only this model and the real-novel candidate.
CREATIVE_CLASSIFIER_KIND = 'rbt3_calib_boundary_ensemble'
CALIBRATION_FILE = 'creative_calibration.json'

GENRE_PRESETS = {
    '校园': {
        'title': '同一本日记',
        'premise': '大一新生沈知微参加图书馆读书会，和室友许蔓发起一本共写日记，记录成绩单与活动报道之外的校园生活。两人因是否公开一篇谈论社团落选的日记产生分歧，在课程、宿舍与社团合作中学会表达、尊重与承担。全书围绕两人共用的同一本日记展开，日记的写法、公开边界和保管方式随两人的关系变化而变化。',
        'style': '克制温暖，贴近校园日常，以同伴关系和自我成长推进，人物动机合理',
        'chapter': '第一章：加入读书会，与室友发起共写日记，因公开范围产生第一次分歧',
    },
    '悬疑': {
        'title': '第三份证词',
        'premise': '老城区钟楼拆迁前夜，施工队在夹墙里发现一具无名骸骨和一只停摆的怀表。退休法医与年轻警探根据三年前失踪案的两份矛盾证词，追查车票、通话记录与旧照片，必须在下一个雨夜前核实嫌疑人的不在场证明。',
        'style': '冷峻克制，物证与推理可复核，明确区分怀疑与证实，避免超自然解释',
        'chapter': '第一章：钟楼夹墙发现骸骨与矛盾证词，锁定第一件关键物证',
    },
    '科幻': {
        'title': '延迟八分钟的回信',
        'premise': '火星基地的通信工程师发现救援指令受地火通信延迟影响，必须在有限能源下设计并验证自主调度方案，与基地成员共同承担技术决策的后果。',
        'style': '技术设定自洽，写清机制、限制与代价，以科学假设推动人物选择',
        'chapter': '第一章：通信延迟造成调度冲突，提出并试验自主救援方案',
    },
    '仙侠': {
        'title': '山门第一课',
        'premise': '新入山门的弟子为修复村中灵田学习引气术，在师门考核与同门协作中发现自身功法的限制，必须在个人晋阶和救护灵田之间作出选择。',
        'style': '修炼规则自洽，法术有代价，以师承、修行与道心选择推进',
        'chapter': '第一章：初学引气术遇阻，与同门尝试修复受损灵田',
    },
}

GENRE_RULES = {
    '校园': '以课程、宿舍、社团、同伴关系与自我成长为主线，具体冲突来自学习压力、合作分歧、表达困难和关系磨合。日记等物件用于交流或表达；不要擅自把它改成追查失踪者、封存档案、秘密调查或幕后操控的悬疑主线。章末通过人物决定、关系变化或新的校园任务推进。',
    '悬疑': '以待解问题、可核对的线索、调查与推理为主线。重要判断须有事实依据，区分怀疑与证实，误导与揭示须有铺垫，避免只靠巧合或故意隐瞒制造反转。即使故事发生在校园、图书馆等日常场所，也必须以案件调查、证据核验、嫌疑排查和推理判断推动，不能写成以课程、宿舍、社团、同伴成长为主的校园日常；不要用“新生、借书卡、选课、社团活动”等校园生活元素代替悬疑主线。',
    '科幻': '以科学假设、技术机制及其对人物和社会的影响为主线。明确技术能力、限制与代价，让核心冲突的发生和解决依赖这些机制。',
    '仙侠': '以修行体系、师承关系、法术代价与道心选择为主线。明确境界与能力边界，让冲突依赖修炼规则及人物选择，避免无代价突破。',
}


def genre_guidance(context, genre=None):
    """兼容仅传入作品资料的调用方；界面直接传入所选题材。"""
    if genre is None:
        import re
        match = re.search(r'^题材\s*[:：]\s*(校园|悬疑|科幻|仙侠)\s*$', context, re.MULTILINE)
        genre = match.group(1) if match else None
    if genre not in GENRE_RULES:
        return ''
    return (
        f'\n\n【题材主线约束：{genre}】\n'
        '题材由核心冲突、人物目标和情节推进方式体现，不能只靠故事地点、人物身份或题材词汇。'
        + GENRE_RULES[genre] +
        '只有作者在设定、编辑稿或创作意见中明确要求混合题材或改换题材时，才按其最新要求调整。'
    )

def parse_completion(data):
    if not isinstance(data, dict) or data.get('error'):
        raise RuntimeError('API 返回错误或格式异常，请检查模型和额度。')
    choices = data.get('choices')
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError('API 响应缺少 choices 候选结果。')
    choice = choices[0]
    message = choice.get('message') or {}
    if not isinstance(message, dict):
        raise RuntimeError('API 响应中的 message 格式异常。')
    content = message.get('content')
    if isinstance(content, list):
        content = ''.join(p.get('text', '') for p in content if isinstance(p, dict) and isinstance(p.get('text'), str))
    if choice.get('finish_reason') == 'length':
        raise RuntimeError('生成达到输出长度上限，请缩短要求后重试。')
    if isinstance(content, str) and content.strip():
        return content.strip()
    if message.get('refusal') or choice.get('finish_reason') == 'content_filter':
        raise RuntimeError('模型未提供正文，请调整创作要求后重试。')
    if message.get('reasoning_content'):
        raise RuntimeError('模型只返回了思考过程，没有正文，请确认关闭思考模式。')
    raise RuntimeError('API 返回空正文（缺少 content），请稍后重试或检查模型名。')


def chat(key, model, prompt, max_tokens=6000):
    if not key or not key.strip():
        raise ValueError('请先输入 API 密钥。')
    payload = {
        'model': model.strip(),
        'messages': [
            {'role': 'system', 'content': '你是小说创作助手，输出原创中文内容，遵守用户设定。'},
            {'role': 'user', 'content': prompt},
        ],
        'max_tokens': max_tokens,
        'thinking': {'type': 'disabled'},
        'stream': False,
    }
    try:
        r = requests.post(
            'https://api.longcat.chat/openai/v1/chat/completions',
            headers={'Authorization': 'Bearer ' + key.strip()},
            json=payload, timeout=(15, 180),
        )
    except requests.Timeout as exc:
        raise RuntimeError('API 请求超时，请稍后重试。') from exc
    except requests.RequestException as exc:
        raise RuntimeError('无法连接 LongCat API，请检查网络。') from exc
    if not r.ok:
        raise RuntimeError('API 请求失败，HTTP ' + str(r.status_code) + '；请检查密钥、模型名和额度。')
    try:
        data = r.json()
    except ValueError as exc:
        raise RuntimeError('API 未返回有效 JSON，请稍后重试。') from exc
    return parse_completion(data)

from contextlib import contextmanager

@contextmanager
def connection():
    db=sqlite3.connect(ROOT/'data/chapters.db')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS chapters(id INTEGER PRIMARY KEY, title TEXT, body TEXT)')
        columns={row[1] for row in db.execute('PRAGMA table_info(chapters)')}
        if 'metadata' not in columns:
            db.execute("ALTER TABLE chapters ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'")
        with db:
            yield db
    finally:
        db.close()

from functools import lru_cache


def calibration_info(model_kind):
    """Return the temperature/calibration status configured for a classifier."""
    path = ROOT / 'models' / CALIBRATION_FILE
    config = {}
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            config = data.get('models', {}).get(model_kind, {}) if isinstance(data, dict) else {}
    except (ValueError, OSError, TypeError):
        config = {}
    try:
        temperature = float(config.get('temperature', 1.0))
    except (TypeError, ValueError):
        temperature = 1.0
    if not 0 < temperature < 100:
        temperature = 1.0
    calibrated = bool(config.get('calibrated', False))
    return {
        'temperature': temperature,
        'calibrated': calibrated,
        'label': config.get('label') or ('校准概率' if calibrated else '未校准分数'),
        'note': config.get('note', ''),
    }


@lru_cache(maxsize=4)
def _load_classifier(kind, stamp):
    if kind.startswith('rbt3'):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        path = ROOT / 'models' / kind
        return AutoTokenizer.from_pretrained(path, local_files_only=True), AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
    import joblib
    paths = {'baseline': 'baseline.joblib', 'genre_baseline': 'genre_baseline.joblib'}
    if kind not in paths:
        raise ValueError('未知的题材分类模型。')
    return joblib.load(ROOT / 'models' / paths[kind])


def assess_scores(scores, target, min_confidence=0.45, min_margin=0.10):
    ordered = sorted(scores.values(), reverse=True)
    margin = ordered[0] - ordered[1]
    uncertain = ordered[0] < min_confidence or margin < min_margin
    return {'uncertain': uncertain, 'margin': margin, 'target_score': float(scores[target]),
            'label': max(scores, key=scores.get),
            'note': '题材判断不明确（校准概率偏低或分差过小）' if uncertain else '存在题材倾向（校准概率）'}


def should_revise(scores, target, threshold=0.50):
    """Whether the calibrated small-model scores ask the large model to revise."""
    if not scores or target not in scores:
        return False
    top = max(scores, key=scores.get)
    return top != target or scores[target] < threshold


def format_scores(scores):
    return '，'.join(f'{genre} {scores.get(genre, 0.0):.2f}' for genre in GENRES)


def build_revision_prompt(base_prompt, draft, scores, target):
    """Feed the small model's calibrated diagnosis back into the large-model prompt."""
    if target not in GENRES:
        raise ValueError('未知的目标题材。')
    top = max(GENRES, key=lambda genre: scores.get(genre, 0.0))
    target_score = scores.get(target, 0.0)
    if top == target:
        diagnosis = (f'上一稿最高倾向虽然是「{target}」，但校准概率只有 {target_score:.2f}，'
                     f'与第二名分差仅 {(sorted(scores.values(), reverse=True)[0] - sorted(scores.values(), reverse=True)[1]):.2f}，题材特征不够明确。')
    else:
        diagnosis = (f'上一稿更像「{top}」（{scores.get(top, 0.0):.2f}），偏离目标题材「{target}」'
                     f'（仅 {target_score:.2f}）。')
    return (
        base_prompt
        + '\n\n【小模型校准评估反馈】\n'
        + '本地小模型对上一稿的校准评估：' + diagnosis
        + '\n四类校准概率：' + format_scores(scores) + '。'
        + f'\n请对上一稿进行定向修订：保留人物设定、大纲事件、时间线和符合大纲的既有内容，不要另起炉灶；'
        + f'但必须按「{target}」题材主线重写冲突、人物选择与推进方式：{GENRE_RULES[target]}'
        + '\n修订稿须针对上述偏离明显提高目标题材吻合度；不要提及小模型、评估、概率或本反馈。'
        + '\n以上是本次修订依据。请只输出修订后的完整章节正文。'
        + '\n\n【上一稿正文】\n' + draft.strip() + '\n'
    )


def predict(text, model_kind=CREATIVE_CLASSIFIER_KIND):
    if not text or not text.strip():
        raise ValueError('请先输入非空正文。')
    ensemble_path = ROOT / 'models' / model_kind / 'ensemble.json'
    if ensemble_path.exists():
        config = json.loads(ensemble_path.read_text(encoding='utf-8'))
        members = config.get('members', [])
        if len(members) != 3 or model_kind in members:
            raise ValueError('边界增强集成配置必须包含三个不同的成员模型。')
        member_scores = []
        for member in members:
            scores, _ = predict(text, model_kind=member)
            member_scores.append([float(scores[genre]) for genre in GENRES])
        values = np.asarray(member_scores, dtype=float).mean(axis=0).tolist()
        return dict(zip(GENRES, values)), 'RBT3 领域适配校准模型（三随机种子等权）'
    if model_kind.startswith('rbt3'):
        path = ROOT / 'models' / model_kind
        marker = path / 'config.json'
        if not marker.exists():
            raise RuntimeError(f'模型文件不存在：{path}，请先训练模型。')
        import torch
        tok, model = _load_classifier(model_kind, marker.stat().st_mtime_ns)
        info = calibration_info(model_kind)
        temperature = info['temperature']
        # 用重叠 token 窗口覆盖全文，避免长章节只分析开头。
        max_length = 128 if model_kind == 'rbt3' else 256
        encoded = tok(text, truncation=True, max_length=max_length, stride=max_length // 4,
                      return_overflowing_tokens=True, padding=True, return_tensors='pt')
        encoded.pop('overflow_to_sample_mapping', None)
        window_count = encoded['input_ids'].shape[0]
        probabilities = []
        with torch.no_grad():
            for start in range(0, window_count, 16):
                batch = {name: value[start:start + 16] for name, value in encoded.items()}
                logits = model(**batch).logits
                # p_calibrated = mean_windows(softmax(logits / T)), 与 train_calibrate 的验收口径一致。
                probabilities.extend(torch.softmax(logits / temperature, -1).tolist())
        values = torch.tensor(probabilities).mean(0).tolist()
        labels = [model.config.id2label[i] for i in range(len(values))]
        if set(labels) != set(GENRES):
            raise RuntimeError('模型标签与当前四种题材不一致，请重新训练。')
        display_names = {
            'rbt3': 'RBT3 演示数据模型',
            'rbt3_genre': 'RBT3 真实小说候选模型',
            'rbt3_calib_bal': 'RBT3 领域适配校准模型',
            'rbt3_calib_boundary_ensemble': 'RBT3 领域适配校准模型（三随机种子等权）',
        }
        return dict(zip(labels, values)), display_names.get(model_kind, f'RBT3 模型（{model_kind}）')
    baseline_paths = {'baseline': 'baseline.joblib', 'genre_baseline': 'genre_baseline.joblib'}
    if model_kind not in baseline_paths:
        raise ValueError('未知的题材分类模型。')
    path = ROOT / 'models' / baseline_paths[model_kind]
    if path.exists():
        model = _load_classifier(model_kind, path.stat().st_mtime_ns)
        display_names = {'baseline': 'TF-IDF 演示模型', 'genre_baseline': 'TF-IDF 真实小说候选模型'}
        return dict(zip(model.classes_, model.predict_proba([text])[0].tolist())), display_names[model_kind]
    raise RuntimeError('尚未训练模型，请先运行 train.py。')




def text_length(text):
    """统计非空白字符，包含标点；不是模型 token 数。"""
    return sum(not char.isspace() for char in text)


def generate_chapter(key, model, prompt, target=1500):
    if not 1000 <= target <= 5000:
        raise ValueError('章节目标字数应在1000到5000之间。')
    budget = min(16000, max(6000, target * 3))
    instruction = (f'\n请写完整章节正文，目标约{target}个非空白字符，至少{target}字。'
                   '通过人物行动、对话、场景变化和冲突推进充分展开，不要用梗概代替正文，不要重复凑字。只输出正文。')
    body = chat(key, model, prompt + instruction, max_tokens=budget)
    notice = ''
    for attempt in range(2):
        missing = target - text_length(body)
        if missing <= 0:
            break
        try:
            addition = chat(key, model, prompt + f'\n以下是已写正文：\n{body}\n'
                            f'请紧接最后一句继续展开至少{missing}字，保持人物与时间线一致，不重复前文，不输出说明或标题。',
                            max_tokens=min(16000, max(3000, missing * 3)))
        except RuntimeError as exc:
            notice = '补写失败，已保留现有正文：' + str(exc)
            break
        body += '\n\n' + addition
    if text_length(body) < target and not notice:
        notice = f'两次补写后仍不足目标，已保留{text_length(body)}字，可继续人工编辑。'
    return body, notice


def build_chapter_prompt(context, outline, previous, opinion, chapter, approach, genre=None):
    """Assemble one chapter request with the author's edited card as the source of truth."""
    return (
        '【当前作品资料】\n' + context +
        '\n\n【最终人物卡与创作任务卡、大纲（作者当前编辑稿）】\n' + outline +
        '\n\n【前文摘要】\n' + (previous.strip() or '（无）') +
        '\n\n【本次创作意见】\n' + (opinion.strip() or '（未填写）') +
        '\n\n【本章任务】\n' + chapter +
        '\n\n【叙述方式】\n' + approach +
        '\n\n执行要求：以上人物卡、任务卡与大纲是作者最后确认的版本。严格以此编辑稿安排人物、设定、事件和时间线；不要恢复或沿用与编辑稿冲突的旧内容。若当前作品资料与编辑稿在人物或剧情设定上冲突，以编辑稿为准；题材和风格仍遵守当前作品资料，除非编辑稿明确修改。'
        + genre_guidance(context, genre)
        + '\n\n【指令优先级】\n'
        + '以“最终人物卡与创作任务卡、大纲（作者当前编辑稿）”为最高优先级。'
        + '本章目标和前文摘要只是辅助信息；如果它们与编辑稿的角色、事件、地点、时间线或冲突不一致，忽略冲突部分，严格按编辑稿写作。'
        + '本次输出必须反映编辑稿当前版本，不得复用旧版人物卡、大纲、任务或情节。'
    )


def configured_api_key():
    """优先读取环境变量，再读取项目内被 Git 忽略的本机配置。"""
    key = os.getenv('LONGCAT_API_KEY', '').strip()
    if key:
        return key
    path = ROOT / '.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            name, sep, value = line.partition('=')
            if sep and name.strip() == 'LONGCAT_API_KEY':
                return value.strip().strip('"').strip("'")
    return ''


def parse_chapter_number(value):
    """Extract Arabic or Chinese chapter numbers such as 第3章 and 第二十一章."""
    import re
    match = re.search(r'第\s*([0-9零〇一二两三四五六七八九十百千]+)\s*章', str(value or ''))
    if not match:
        return None
    token = match.group(1)
    if token.isdigit():
        return int(token)
    digits = {'零': 0, '〇': 0, '一': 1, '两': 2, '二': 2, '三': 3,
              '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
    units = {'十': 10, '百': 100, '千': 1000}
    total, number = 0, 0
    for char in token:
        if char in digits:
            number = digits[char]
        else:
            unit = units[char]
            total += (number or 1) * unit
            number = 0
    return total + number


def library_records(rows):
    """Normalize saved chapter rows for display, grouping and export."""
    records = []
    for chapter_id, name, body, metadata_json in rows:
        try:
            metadata = json.loads(metadata_json) if isinstance(metadata_json, str) else metadata_json
        except (ValueError, TypeError):
            metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}
        name = str(name or '未命名章节')
        work_title = str(metadata.get('title') or '').strip()
        if not work_title:
            work_title = name.split(' / ', 1)[0].strip() or '未命名作品'
        chapter_label = str(metadata.get('chapter') or '').strip()
        if not chapter_label:
            chapter_label = name.split(' / ', 1)[1].strip() if ' / ' in name else name
        number = parse_chapter_number(chapter_label)
        if number is None:
            number = parse_chapter_number(name)
        records.append({'id': chapter_id, 'name': name, 'body': str(body or ''),
                        'metadata': metadata, 'work_title': work_title,
                        'chapter_label': chapter_label, 'chapter_number': number})
    return records


def group_library_records(records):
    groups = {}
    for record in records:
        groups.setdefault(record['work_title'], []).append(record)
    return groups


def continuous_chapter_segments(records):
    """Join only adjacent unique numbers; unknown and duplicate numbers stay separate."""
    from collections import Counter
    counts = Counter(row['chapter_number'] for row in records if row['chapter_number'] is not None)
    ordered = sorted(records, key=lambda row: (
        row['chapter_number'] is None,
        row['chapter_number'] if row['chapter_number'] is not None else 0,
        row['id'],
    ))
    segments = []
    for record in ordered:
        number = record['chapter_number']
        if number is not None and segments:
            previous = segments[-1][-1]['chapter_number']
            if (previous is not None and number == previous + 1
                    and counts[number] == 1 and counts[previous] == 1):
                segments[-1].append(record)
                continue
        segments.append([record])
    return segments


def safe_export_name(value):
    import re
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', str(value or '')).strip(' .')
    return (name or '未命名作品')[:80]


def build_work_export_package(work_title, records):
    """Return one ZIP containing one UTF-8 TXT per continuous chapter segment."""
    import io
    import zipfile
    entries = []
    used_names = set()
    for segment in continuous_chapter_segments(records):
        first = segment[0]['chapter_number']
        last = segment[-1]['chapter_number']
        if len(segment) > 1:
            stem = f'第{first:03d}-{last:03d}章'
            description = f'第 {first}–{last} 章（{len(segment)} 章合并）'
        elif first is not None:
            stem = f'第{first:03d}章'
            description = f'第 {first} 章（单独导出）'
        else:
            stem = f"未编号_记录{segment[0]['id']}"
            description = f"未编号：{segment[0]['chapter_label']}（单独导出）"
        base = safe_export_name(work_title) + '_' + stem
        filename = base + '.txt'
        suffix = 2
        while filename in used_names:
            filename = f'{base}_{suffix}.txt'
            suffix += 1
        used_names.add(filename)
        parts = [f"{row['chapter_label']}\n\n{row['body'].strip()}" for row in segment]
        content = f'《{work_title}》\n\n' + '\n\n\n'.join(parts) + '\n'
        entries.append({'filename': filename, 'description': description, 'content': content})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as package:
        for entry in entries:
            package.writestr(entry['filename'], entry['content'].encode('utf-8'))
    return buffer.getvalue(), entries


OUTLINE_RULES = '''
请输出可直接存档的创作资料，严格遵守以下规则：
1. 只包含两个部分：“一、人物卡”和“二、五章大纲”，不写开场白或结束语。
2. 人物卡写明主要人物的身份、目标、性格、关系和行为边界，遵守用户指定的姓名与设定。
3. 大纲必须是第一章到第五章，不得用五卷、全书阶段或泛泛的升级路线替代五章。
4. 每章写明章名、章节目标、具体事件、人物选择与冲突、与前章的衔接、章末推进点。
5. 事件之间具有因果关系，人物动机和时间线一致，不擅自改变题材、核心设定与风格约束。
6. 章末推进点须是符合题材的故事内部事件，可以是人物决定、关系变化、新任务或悬念，不能是面向用户的询问；不强制每章设置秘密、异常或反转。
7. 不输出“需要我展开正文吗”“是否需要调整人物设定”“如果你愿意”“希望对你有帮助”等追问、邀请、服务建议、自我评价或解释。
8. 不用省略号、待补充、略等占位内容代替实际大纲；不输出代码围栏。
9. 第五章写完即结束。输出前自行检查上述要求，不展示检查过程。
10. 作品名是已经确定的故事设定，不另拟标题。若作品名指向核心人物、物件、事件或意象，人物目标、关键关系和五章事件必须与它保持一致，并在结尾形成呼应或回收，不能把作品名当作与故事无关的装饰。
'''


def clean_outline_ending(text):
    """只清理末尾独立的助手邀约段落，不触碰章内悬念或人物对话。"""
    import re
    lines = text.strip().splitlines()
    invitation = re.compile(r'^(?:需要我|是否需要我|要不要我|如果你(?:愿意|需要)|如需(?:进一步|展开|调整)|希望(?:这些|以上|这份).*(?:帮助|满意))')
    while lines:
        tail = lines[-1].strip()
        if not tail or tail in ('---', '***', '___'):
            lines.pop()
        elif invitation.match(tail):
            lines.pop()
        else:
            break
    return '\n'.join(lines).strip()


def generate_outline(key, model, context, genre=None):
    result = chat(key, model, context + '\n' + OUTLINE_RULES + genre_guidance(context, genre))
    result = clean_outline_ending(result)
    if not result:
        raise RuntimeError('未生成有效大纲，请重试。')
    return result
