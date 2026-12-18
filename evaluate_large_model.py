"""Controlled evaluation of large-model generation with and without the small model.

For every held-out prompt (large_model_eval_specs.SPECS):
  A. 大模型直接生成（app 同款 prompt 结构，固定叙述方式）
  B. 大模型无小模型反馈的通用重写（仅在 A 触发 should_revise 的样本上多调用 1 次）
  C. 大模型+小模型闭环修订（app 策略：build_revision_prompt 反馈校准诊断，仅当目标题材
     校准概率提升时采用修订稿）
All conditions use the same model, system prompt, target length and calibrated
classifier. Generated texts are stored in data/large_model_eval.json so the
experiment is reproducible and the report can be regenerated without new calls.

Usage (from E:\\modeltest):
    .\\.venv\\Scripts\\python.exe evaluate_large_model.py --workers 4
    .\\.venv\\Scripts\\python.exe evaluate_large_model.py --report-only
"""
import argparse
import concurrent.futures as cf
import json
import time
from collections import Counter
from pathlib import Path

import core
from large_model_eval_specs import SPECS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'large_model_eval.json'
REPORT_JSON = ROOT / 'reports' / 'large_model_eval.json'
REPORT_MD = ROOT / 'reports' / '大模型生成对照实验.md'
TARGET_CHARS = 1000
THRESHOLD = 0.50
APPROACH = '用具体行动推进'


def build_base_prompt(spec):
    context = f"作品：{spec['title']}\n题材：{spec['genre']}\n设定：{spec['premise']}\n风格：{spec['style']}"
    outline = ('一、人物卡\n按创作设定中的人物身份、目标、性格、关系与行为边界展开。\n'
               f"二、五章大纲\n第一章：{spec['chapter']}\n"
               '第二章至第五章：围绕第一章留下的冲突与线索继续推进。')
    return core.build_chapter_prompt(
        context, outline, '', '', f"第一章：{spec['chapter']}", APPROACH, genre=spec['genre']
    )


def build_blind_prompt(base_prompt, draft, target):
    """Generic rewrite request: target genre rules are present in base_prompt, but no
    small-model calibrated scores or top-label diagnosis are included."""
    return (
        base_prompt
        + '\n\n【通用修订要求】\n'
        + f'上一稿如下。请保留人物、设定与大纲事件，重写一版更符合「{target}」题材主线的完整章节：'
          '强化该题材的核心冲突、人物目标和推进方式，只输出修订后的完整章节正文。\n'
        + '\n【上一稿正文】\n' + draft.strip() + '\n'
    )


def generate_with_retries(key, model, prompt, target, retries=3):
    last_error = ''
    for attempt in range(retries + 1):
        started = time.time()
        try:
            body, notice = core.generate_chapter(key, model, prompt, target)
            return body, notice, round(time.time() - started, 2)
        except Exception as exc:  # network / API failure
            last_error = str(exc)
            time.sleep(4 + attempt * 4)
    raise RuntimeError(last_error or 'generation failed')


def load_rows():
    if not DATA.exists():
        return {}
    rows = json.loads(DATA.read_text(encoding='utf-8'))
    return {row['id']: row for row in rows if isinstance(row, dict) and 'id' in row}


def reuse_first_drafts(rows, source_path):
    """Copy only A first drafts, never the old classifier scores or revisions.

    Existing current-experiment rows are left intact for resumable execution.
    The source prompt must match today's generation prompt; otherwise reusing A
    would silently change the controlled condition.
    """
    source = json.loads(source_path.read_text(encoding='utf-8'))
    source = {row['id']: row for row in source}
    for spec in SPECS:
        old = source.get(spec['id'], {})
        if not old.get('base_body'):
            raise ValueError(f'Missing reusable first draft: {spec["id"]}')
        expected_prompt = build_base_prompt(spec)
        if old.get('base_prompt') != expected_prompt:
            raise ValueError(f'Base prompt changed; cannot reuse {spec["id"]} without a new A run')
        if spec['id'] in rows:
            if rows[spec['id']].get('base_body') != old['base_body']:
                raise ValueError(f'Current data has a different first draft: {spec["id"]}')
            continue
        rows[spec['id']] = {
            **spec,
            'base_prompt': old['base_prompt'], 'base_body': old['base_body'],
            'base_notice': old.get('base_notice', ''), 'base_seconds': old.get('base_seconds'),
            'base_reused_from': source_path.name,
            'base_original_classifier': old.get('base_kind', 'unknown'),
        }
    return rows


def save_rows(rows):
    DATA.parent.mkdir(exist_ok=True)
    ordered = [rows[spec['id']] for spec in SPECS if spec['id'] in rows]
    DATA.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding='utf-8')


def ensure_rows(rows, args):
    for spec in SPECS:
        row = rows.setdefault(spec['id'], {})
        row.update({**spec, 'model': args.model, 'target_chars': args.target, 'threshold': args.threshold})
        if not row.get('base_prompt'):
            row['base_prompt'] = build_base_prompt(spec)
    return rows


def predict_scores(text):
    scores, kind = core.predict(text, model_kind=args.classifier)
    return {label: float(value) for label, value in scores.items()}, kind


def run_generation_phase(tasks, workers, label):
    """tasks: list of (row_id, field_prefix, prompt). Writes results into rows."""
    if not tasks:
        return
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(generate_with_retries, key, args.model, prompt, args.target): (rid, prefix)
                   for rid, prefix, prompt in tasks}
        done = 0
        for future in cf.as_completed(futures):
            rid, prefix = futures[future]
            done += 1
            try:
                body, notice, seconds = future.result()
            except Exception as exc:
                print(f'FAIL {rid} {prefix}: {exc}', flush=True)
                continue
            row = rows[rid]
            row[f'{prefix}_body'] = body
            row[f'{prefix}_notice'] = notice
            row[f'{prefix}_seconds'] = seconds
            rows[rid] = row
            save_rows(rows)
            print(f'done {label} {rid} ({done}/{len(tasks)}) {core.text_length(body)} chars {seconds}s', flush=True)


def score_rows(rows, body_field, prefix):
    changed = False
    for spec in SPECS:
        row = rows.get(spec['id'])
        if not row or not row.get(body_field) or row.get(f'{prefix}_scores'):
            continue
        started = time.perf_counter()
        scores, kind = predict_scores(row[body_field])
        row[f'{prefix}_scoring_seconds'] = round(time.perf_counter() - started, 3)
        row[f'{prefix}_scores'] = scores
        row[f'{prefix}_assessment'] = core.assess_scores(scores, row['genre'])
        row[f'{prefix}_kind'] = kind
        if prefix == 'base':
            row['triggered'] = core.should_revise(scores, row['genre'], row.get('threshold', THRESHOLD))
        if prefix == 'feedback':
            row['feedback_accepted'] = bool(
                scores.get(row['genre'], 0.0) > row['base_scores'].get(row['genre'], 0.0) + 1e-9
            )
        rows[spec['id']] = row
        changed = True
    if changed:
        save_rows(rows)


def finalize_rows(rows):
    for spec in SPECS:
        row = rows.get(spec['id'])
        if not row or not row.get('base_scores'):
            continue
        if row.get('triggered') and not (row.get('blind_scores') and row.get('feedback_scores')):
            # A failed/partial revision arm must not enter a supposedly complete report.
            row['done'] = False
            continue
        if row.get('triggered') and row.get('feedback_scores') and row.get('feedback_accepted'):
            row['final_body'] = row['feedback_body']
            row['final_scores'] = row['feedback_scores']
            row['final_source'] = 'feedback'
        else:
            row['final_body'] = row['base_body']
            row['final_scores'] = row['base_scores']
            row['final_source'] = 'base'
        row['done'] = True
    save_rows(rows)


def completed_rows(rows):
    return [rows[spec['id']] for spec in SPECS if rows.get(spec['id'], {}).get('done')]


def summarize(subset, body_key, scores_key):
    n = len(subset)
    if not n:
        return {}
    labels = [max(row[scores_key], key=row[scores_key].get) for row in subset]
    targets = [row['genre'] for row in subset]
    target_probs = [row[scores_key][row['genre']] for row in subset]
    max_probs = [max(row[scores_key].values()) for row in subset]
    chars = [core.text_length(row[body_key]) for row in subset]
    uncertain = [core.assess_scores(row[scores_key], row['genre'])['uncertain'] for row in subset]
    passing = [not core.should_revise(row[scores_key], row['genre'], row.get('threshold', THRESHOLD)) for row in subset]
    return {
        'n': n,
        'top1_accuracy': round(sum(a == b for a, b in zip(labels, targets)) / n, 4),
        'pass_rate': round(sum(passing) / n, 4),
        'mean_target_probability': round(sum(target_probs) / n, 4),
        'mean_max_probability': round(sum(max_probs) / n, 4),
        'uncertain_rate': round(sum(uncertain) / n, 4),
        'mean_chars': round(sum(chars) / n, 1),
        'min_chars': min(chars),
        'max_chars': max(chars),
        'length_ge_target_rate': round(sum(c >= TARGET_CHARS for c in chars) / n, 4),
        'predicted_labels': dict(Counter(labels)),
    }


def paired(subset, key_a, key_b):
    improved = equal = worse = 0
    deltas = []
    for row in subset:
        target = row['genre']
        a = row[f'{key_a}_scores'][target]
        b = row[f'{key_b}_scores'][target]
        deltas.append(b - a)
        if b > a + 1e-9:
            improved += 1
        elif b < a - 1e-9:
            worse += 1
        else:
            equal += 1
    n = len(subset)
    return {
        'n': n, 'improved': improved, 'equal': equal, 'worse': worse,
        'mean_target_delta': round(sum(deltas) / n, 4) if n else 0.0,
    }


def build_report(rows, args):
    done = completed_rows(rows)
    triggered = [row for row in done if row.get('triggered')]
    both_revisions = [row for row in triggered if row.get('blind_scores') and row.get('feedback_scores')]
    report = {
        'experiment': 'large_model_generation_control',
        'model': args.model,
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'date': time.strftime('%Y-%m-%d'),
        'settings': {
            'cases_total': len(SPECS),
            'cases_completed': len(done),
            'prompts_source': 'large_model_eval_specs.py（全部为新增留出设定，不在任何生成/校准/训练语料中）',
            'target_chars': args.target,
            'revision_threshold': args.threshold,
            'classifier': args.classifier,
            'classifier_calibration': core.calibration_info(args.classifier),
            'base_reused_from': args.reuse_base_from or None,
        },
        'artifacts': {
            'data': str(DATA.relative_to(ROOT)),
            'report_json': str(REPORT_JSON.relative_to(ROOT)),
            'report_md': str(REPORT_MD.relative_to(ROOT)),
        },
        'conditions': {
            'A_initial': '大模型按 app 提示词结构直接生成首稿',
            'B_blind_rewrite': '仅 A 触发 should_revise 时：同一模型按通用修订要求重写（保留题材规则，无小模型诊断）',
            'C_feedback_rewrite': '仅 A 触发 should_revise 时：build_revision_prompt 把校准概率/最高倾向/题材规则反馈给大模型重写',
            'C_app_final': 'app 实际策略：C 修订稿目标题材校准概率提升才采用，否则保留 A',
        },
        'samples': {
            row['id']: {
                'genre': row['genre'],
                'title': row['title'],
                'triggered': row.get('triggered', False),
                'base_scores': row.get('base_scores'),
                'blind_scores': row.get('blind_scores'),
                'feedback_scores': row.get('feedback_scores'),
                'final_source': row.get('final_source'),
                'feedback_accepted': row.get('feedback_accepted'),
                'base_chars': core.text_length(row['base_body']) if row.get('base_body') else None,
                'blind_same_as_base': row.get('blind_body') == row.get('base_body') if row.get('blind_body') else None,
                'feedback_same_as_base': row.get('feedback_body') == row.get('base_body') if row.get('feedback_body') else None,
                'base_notice': row.get('base_notice'),
                'feedback_notice': row.get('feedback_notice'),
            } for row in done
        },
        'all_cases': {
            'A_initial': summarize(done, 'base_body', 'base_scores'),
            'C_app_final': summarize(done, 'final_body', 'final_scores'),
        },
        'triggered_cases': {
            'n': len(triggered),
            'A_initial': summarize(triggered, 'base_body', 'base_scores'),
            'B_blind_rewrite_raw': summarize(triggered, 'blind_body', 'blind_scores') if triggered else {},
            'C_feedback_rewrite_raw': summarize(triggered, 'feedback_body', 'feedback_scores') if triggered else {},
            'C_app_final': summarize(triggered, 'final_body', 'final_scores') if triggered else {},
            'C_accepted': sum(bool(row.get('feedback_accepted')) for row in triggered),
        },
        'paired_on_triggered': {
            'B_vs_A': paired(both_revisions, 'base', 'blind'),
            'C_vs_A': paired(both_revisions, 'base', 'feedback'),
            'C_vs_B': paired(both_revisions, 'blind', 'feedback'),
        },
        'by_genre': {},
        'timing': {
            'initial_mean_seconds': round(sum(r.get('base_seconds', 0) for r in done) / max(len(done), 1), 2),
            'blind_mean_seconds': round(sum(r.get('blind_seconds', 0) for r in triggered if r.get('blind_seconds')) / max(sum(1 for r in triggered if r.get('blind_seconds')), 1), 2),
            'feedback_mean_seconds': round(sum(r.get('feedback_seconds', 0) for r in triggered if r.get('feedback_seconds')) / max(sum(1 for r in triggered if r.get('feedback_seconds')), 1), 2),
            'generation_calls_base': 0 if args.reuse_base_from else len(done),
            'generation_calls_revision': sum(1 for r in triggered if r.get('blind_body')) + sum(1 for r in triggered if r.get('feedback_body')),
            'base_reused': bool(args.reuse_base_from),
            'base_scoring_mean_seconds': round(sum(r.get('base_scoring_seconds', 0) for r in done) / max(len(done), 1), 3),
            'revision_scoring_mean_seconds': round(sum(r.get(key, 0) for r in triggered for key in ('blind_scoring_seconds', 'feedback_scoring_seconds')) /
                                                   max(2 * len(triggered), 1), 3),
        },
    }
    for genre in core.GENRES:
        subset = [r for r in done if r['genre'] == genre]
        report['by_genre'][genre] = {
            'n': len(subset),
            'triggered': sum(1 for r in subset if r.get('triggered')),
            'A_initial': summarize(subset, 'base_body', 'base_scores'),
            'C_app_final': summarize(subset, 'final_body', 'final_scores'),
        }
    return report


def pct(value):
    return f'{value * 100:.1f}%'


def render_markdown(report):
    s = report['settings']
    if not s['cases_completed']:
        return '# 大模型生成对照实验\n\n尚未生成任何样本，请先运行 `evaluate_large_model.py --workers 4`。\n'
    all_cases = report['all_cases']
    trig = report['triggered_cases']
    lines = []
    lines.append('# 大模型生成对照实验（大模型单独 vs 大模型+小模型闭环）')
    lines.append('')
    lines.append(f"实验时间：{report['generated_at']}；生成模型：**{report['model']}**；小模型：**{s['classifier']}**（{s['classifier_calibration']['label']}，T={s['classifier_calibration']['temperature']:.2f}）。")
    lines.append('')
    lines.append('## 1. 目的与设计')
    lines.append('')
    lines.append('任务书要求“测试和分析大模型和小模型各自效果，包括优势和不足”。本实验在大模型侧做正式对照：')
    lines.append('')
    lines.append('- **A 大模型直接生成**：按与创作台一致的提示词结构（`build_chapter_prompt` + 题材主线约束，固定“用具体行动推进”），由 LongCat 生成首稿。')
    lines.append('- **B 大模型通用重写（无小模型反馈）**：仅对 A 触发联动条件（最高倾向不是目标题材，或目标题材校准概率 < 阈值）的样本，让大模型按通用修订要求再写一版，提示词中仍含题材规则，但**不含**小模型的校准概率和诊断。')
    lines.append('- **C 大模型+小模型闭环**：同样只对触发样本，用 `core.build_revision_prompt` 把小模型校准诊断（最高倾向、四类校准概率、目标题材规则）和上一稿反馈给大模型重写；按 app 实际策略，**目标题材校准概率提升才采用**，否则保留首稿（C app 最终）。')
    lines.append('')
    lines.append(f"设置：{s['cases_total']} 条新增留出设定（4 题材 × 4 条，全部不在现有生成/校准/训练语料中），目标约 {s['target_chars']} 个非空白字符，触发阈值 {s['revision_threshold']}，小模型为 `{s['classifier']}`（T={s['classifier_calibration']['temperature']:.2f} 校准概率）。")
    if s.get('base_reused_from'):
        lines.append('')
        lines.append(f"A 首稿原样复用 `{s['base_reused_from']}`，没有重新生成；所有 A 评分、触发判断和本轮 B/C 修订均由 `{s['classifier']}` 重新计算。旧小模型评分和旧修订稿未复制到本轮数据。")
    lines.append('')
    lines.append('## 2. 主结果（全部完成样本）')
    lines.append('')
    lines.append(f"完成样本：{s['cases_completed']}/{s['cases_total']}；其中触发联动条件的样本：{trig['n']} 条。")
    lines.append('')
    lines.append('| 条件 | Top-1 题材准确率 | 达标率* | 目标题材平均校准概率 | 不确定率** | 平均字数 | 达到目标字数比例 |')
    lines.append('|---|---|---|---|---|---|---|')
    for label, key in [('A 大模型直接生成', 'A_initial'), ('C 闭环最终（app 策略）', 'C_app_final')]:
        m = all_cases[key]
        lines.append(f"| {label} | {pct(m['top1_accuracy'])} | {pct(m['pass_rate'])} | {m['mean_target_probability']:.3f} | {pct(m['uncertain_rate'])} | {m['mean_chars']:.0f} | {pct(m['length_ge_target_rate'])} |")
    lines.append('')
    lines.append('\\* 达标率：最高倾向等于目标题材且目标题材校准概率 ≥ 阈值。\\*\\* 不确定率：最高校准概率 < 0.45 或前两名分差 < 0.10。')
    if report.get('old_classifier_comparison'):
        old = report['old_classifier_comparison']
        old_all = old['old_all_cases']
        old_trig = old['old_triggered_cases']
        lines.append('')
        lines.append('### 与旧小模型成绩单对比（同一批 A 首稿）')
        lines.append('')
        lines.append('| 指标 | 旧组合 | 新组合 |')
        lines.append('|---|---:|---:|')
        lines.append(f"| 小模型 | {old['old_classifier']} | {s['classifier']} |")
        lines.append(f"| A 首稿 Top-1 | {pct(old_all['A_initial']['top1_accuracy'])} | {pct(all_cases['A_initial']['top1_accuracy'])} |")
        lines.append(f"| A 首稿达标率 | {pct(old_all['A_initial']['pass_rate'])} | {pct(all_cases['A_initial']['pass_rate'])} |")
        lines.append(f"| A 首稿目标平均概率 | {old_all['A_initial']['mean_target_probability']:.3f} | {all_cases['A_initial']['mean_target_probability']:.3f} |")
        lines.append(f"| 触发修订数 | {old_trig['n']} | {trig['n']} |")
        lines.append(f"| C 闭环最终 Top-1 | {pct(old_all['C_app_final']['top1_accuracy'])} | {pct(all_cases['C_app_final']['top1_accuracy'])} |")
        lines.append(f"| C 闭环最终达标率 | {pct(old_all['C_app_final']['pass_rate'])} | {pct(all_cases['C_app_final']['pass_rate'])} |")
        lines.append(f"| C 闭环最终目标平均概率 | {old_all['C_app_final']['mean_target_probability']:.3f} | {all_cases['C_app_final']['mean_target_probability']:.3f} |")
        lines.append('')
        lines.append('注意：旧、新组合的触发集合可能不同，因此“触发样本均值”不能直接当作同一子集的严格配对比较；上表全体 16 条结果使用完全相同的 A 首稿。')
    lines.append('')
    lines.append('## 3. 触发联动样本上的三种条件对比')
    lines.append('')
    if trig['n']:
        lines.append('| 条件（仅触发样本） | Top-1 准确率 | 达标率 | 目标题材平均校准概率 | 不确定率 | 平均字数 |')
        lines.append('|---|---|---|---|---|---|')
        for label, key in [('A 首稿', 'A_initial'), ('B 通用重写','B_blind_rewrite_raw'), ('C 小模型反馈重写（原始修订稿）','C_feedback_rewrite_raw'), ('C 闭环最终（app 策略）','C_app_final')]:
            m = trig.get(key) or {}
            if m:
                lines.append(f"| {label} | {pct(m['top1_accuracy'])} | {pct(m['pass_rate'])} | {m['mean_target_probability']:.3f} | {pct(m['uncertain_rate'])} | {m['mean_chars']:.0f} |")
        pair = report['paired_on_triggered']
        lines.append('')
        lines.append('配对比较（目标题材校准概率，逐样本；B/C 只统计同时具备两侧结果的样本）：')
        lines.append('')
        lines.append('| 比较 | 样本数 | 提升 / 持平 / 下降 | 平均变化 |')
        lines.append('|---|---|---|---|')
        for label, key in [('B 对比 A', 'B_vs_A'), ('C 对比 A', 'C_vs_A'), ('C 对比 B', 'C_vs_B')]:
            p = pair[key]
            lines.append(f"| {label} | {p['n']} | {p['improved']} / {p['equal']} / {p['worse']} | {p['mean_target_delta']:+.3f} |")
        lines.append('')
        lines.append(f"C 闭环接受修订稿：{trig['C_accepted']}/{trig['n']} 条（未被接受时保留首稿）。")
        lines.append('')
        lines.append('逐条样本（Top-1 倾向 / 目标题材校准概率）：')
        lines.append('')
        lines.append('| 样本 | 目标题材 | A 首稿 | B 通用重写 | C 反馈重写 | 闭环最终 |')
        lines.append('|---|---|---|---|---|---|')
        for sid, item in report.get('samples', {}).items():
            def cell(scores, suffix=''):
                if not scores:
                    return '—'
                top = max(scores, key=scores.get)
                return f"{top} / {scores[item['genre']]:.3f}{suffix}"
            note = ''
            if item.get('feedback_accepted'):
                note = '（采用修订）'
            elif item.get('triggered'):
                note = '（未采用）'
            lines.append(f"| {sid} | {item['genre']} | {cell(item['base_scores'])} | {cell(item['blind_scores'])} | {cell(item['feedback_scores'])} | {item['final_source']}{note} |")
        lines.append('')
        unchanged = [sid for sid, item in report.get('samples', {}).items()
                     if item.get('triggered') and (item.get('blind_same_as_base') or item.get('feedback_same_as_base'))]
        if unchanged:
            lines.append(f"注：{', '.join(unchanged)} 的部分重写结果与首稿相同（API 重复采样/提示词边界导致），已如实保留，不计为改善。")
    else:
        lines.append('没有样本触发联动条件。')
    lines.append('')
    lines.append('## 4. 分题材结果')
    lines.append('')
    lines.append('| 题材 | 样本数 | 触发数 | A 首稿 Top-1 | A 平均目标概率 | C 最终 Top-1 | C 平均目标概率 |')
    lines.append('|---|---|---|---|---|---|---|')
    for genre in core.GENRES:
        item = report['by_genre'][genre]
        a = item['A_initial']
        c = item['C_app_final']
        lines.append(f"| {genre} | {item['n']} | {item['triggered']} | {pct(a['top1_accuracy'])} | {a['mean_target_probability']:.3f} | {pct(c['top1_accuracy'])} | {c['mean_target_probability']:.3f} |")
    lines.append('')
    lines.append('## 5. 耗时与调用量')
    lines.append('')
    if report['timing'].get('base_reused'):
        lines.append(f"- A 首稿复用旧实验，本轮首稿 API 调用为 0；原实验首稿平均生成耗时 {report['timing']['initial_mean_seconds']:.1f} 秒/章，仅供背景参考。")
    else:
        lines.append(f"- 首稿生成平均耗时：{report['timing']['initial_mean_seconds']:.1f} 秒/章（{report['timing']['generation_calls_base']} 次生成调用）。")
    lines.append(f"- 触发样本的通用重写平均耗时：{report['timing']['blind_mean_seconds']:.1f} 秒/章；小模型反馈重写平均耗时：{report['timing']['feedback_mean_seconds']:.1f} 秒/章；两条件各多 1 次大模型调用（合计 {report['timing']['generation_calls_revision']} 次修订生成调用，不含自动补写）。")
    lines.append(f"- 当前小模型 A 首稿平均评分耗时：{report['timing']['base_scoring_mean_seconds']:.3f} 秒/章；B/C 修订稿平均评分耗时：{report['timing']['revision_scoring_mean_seconds']:.3f} 秒/章。该耗时与大模型 API 生成分开记录。")
    lines.append('')
    lines.append('## 6. 结论与不足')
    lines.append('')
    a = all_cases['A_initial']; c = all_cases['C_app_final']
    lines.append(f"- **大模型单独生成**：{s['cases_completed']} 条样本中题材 Top-1 准确率 {pct(a['top1_accuracy'])}、达标率 {pct(a['pass_rate'])}、平均 {a['mean_chars']:.0f} 字（达到目标字数比例 {pct(a['length_ge_target_rate'])}）。大模型的优势是稳定产出完整长篇正文，但题材主线的稳定性并非每题都达标。")
    if trig['n']:
        lines.append(f"- **小模型联动的作用**：{trig['n']} 条触发样本中，C 闭环接受修订 {trig['C_accepted']} 条，最终达标率从 {pct(trig['A_initial']['pass_rate'])} 变为 {pct(trig['C_app_final']['pass_rate'])}，平均目标题材校准概率从 {trig['A_initial']['mean_target_probability']:.3f} 变为 {trig['C_app_final']['mean_target_probability']:.3f}；配对比较见第3节。")
        lines.append(f"- **小模型反馈 vs 盲目重写**：C 相对 B 的配对平均目标概率变化为 {report['paired_on_triggered']['C_vs_B']['mean_target_delta']:+.3f}（提升/持平/下降 {report['paired_on_triggered']['C_vs_B']['improved']}/{report['paired_on_triggered']['C_vs_B']['equal']}/{report['paired_on_triggered']['C_vs_B']['worse']}），用于判断收益是否来自小模型诊断而不是多调用一次大模型。")
        unresolved = []
        for sid, item in report['samples'].items():
            if not item.get('feedback_accepted'):
                continue
            scores = item.get('feedback_scores') or {}
            if max(scores, key=scores.get) != item['genre'] or scores.get(item['genre'], 0) < s['revision_threshold']:
                unresolved.append(f"{sid}（{item['genre']}→{max(scores, key=scores.get)} / {scores.get(item['genre'], 0):.3f}）")
        if unresolved:
            lines.append(f"- **采用不等于修复**：{len(unresolved)} 条已采用的反馈修订仍未达标：{'、'.join(unresolved)}。当前“目标概率严格提高就采用”的规则只能防止变差，不能保证 Top-1 纠正或达到阈值。")
    base_errors = [f"{sid}（{item['genre']}→{max(item['base_scores'], key=item['base_scores'].get)}）"
                   for sid, item in report.get('samples', {}).items()
                   if item.get('base_scores') and max(item['base_scores'], key=item['base_scores'].get) != item['genre']]
    if base_errors:
        lines.append(f"- **小模型侧的优势与不足**：优势是本地、可对每个候选给出校准概率并驱动闭环；不足是它只判断题材倾向，不能判断文学质量。本次 A 首稿仍有 {len(base_errors)} 条 Top-1 误判：{'、'.join(base_errors)}。")
    else:
        lines.append('- **小模型侧的优势与不足**：本次 16 条 A 首稿 Top-1 均正确，但样本量很小；它仍只判断题材倾向，不能判断文学质量，也不能据此宣称其他校园悬疑、仙侠或跨界文本不会误判。')
    lines.append(f"- **实验局限**：样本量仅 {s['cases_completed']} 条（每题材 4 条）、单次采样单模型（{report['model']}），代表性有限；用同一小模型作为生成效果的题材裁判存在循环性；B/C 只做 1 轮修订，换生成器或提示词后泛化未测；API 的单次随机采样使个别重写结果与首稿相同或略有下降。")
    lines.append('')
    lines.append('## 7. 复现')
    lines.append('')
    lines.append('```powershell')
    command = (f'.\\.venv\\Scripts\\python.exe evaluate_large_model.py --classifier {args.classifier} '
               f'--data "{args.data}" --report-json "{args.report_json}" --report-md "{args.report_md}" --workers {args.workers}')
    if args.reuse_base_from:
        command += f' --reuse-base-from "{args.reuse_base_from}"'
    if args.compare_old_report:
        command += f' --compare-old-report "{args.compare_old_report}"'
    lines.append(command)
    lines.append(command + ' --report-only')
    lines.append('```')
    lines.append('')
    artifacts = report.get('artifacts', {})
    lines.append(f"数据：`{artifacts.get('data', 'data/large_model_eval.json')}`；指标：`{artifacts.get('report_json', 'reports/large_model_eval.json')}`；本报告：`{artifacts.get('report_md', 'reports/大模型生成对照实验.md')}`。")
    lines.append('')
    return '\n'.join(lines)


def main():
    global args, key, rows, DATA, REPORT_JSON, REPORT_MD
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='LongCat-2.5')
    parser.add_argument('--classifier', default='rbt3_calib_bal',
                        help='classifier used consistently for A/B/C scoring and feedback')
    parser.add_argument('--data', default='data/large_model_eval.json')
    parser.add_argument('--report-json', default='reports/large_model_eval.json')
    parser.add_argument('--report-md', default='reports/大模型生成对照实验.md')
    parser.add_argument('--reuse-base-from', default='',
                        help='existing experiment JSON: reuse only A prompts/bodies, never old scores')
    parser.add_argument('--prepare-base-only', action='store_true',
                        help='score A and stop before any API revision calls')
    parser.add_argument('--compare-old-report', default='',
                        help='optional old report JSON for a same-A historical comparison')
    parser.add_argument('--target', type=int, default=TARGET_CHARS)
    parser.add_argument('--threshold', type=float, default=THRESHOLD)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--report-only', action='store_true')
    parser.add_argument('--refresh-revisions', action='store_true',
                        help='regenerate B/C revisions after a prompt fix (keeps A first drafts)')
    parser.add_argument('--refresh-cases', default='',
                        help='comma-separated case ids for --refresh-revisions; default: all triggered cases')
    args = parser.parse_args()
    DATA = (ROOT / args.data).resolve()
    REPORT_JSON = (ROOT / args.report_json).resolve()
    REPORT_MD = (ROOT / args.report_md).resolve()
    rows = load_rows()
    if args.reuse_base_from:
        rows = reuse_first_drafts(rows, (ROOT / args.reuse_base_from).resolve())
    rows = ensure_rows(rows, args)
    save_rows(rows)

    if not args.report_only:
        key = core.configured_api_key()
        if not key and not args.prepare_base_only:
            raise SystemExit('未配置 LONGCAT_API_KEY。')
        # 预热本次指定的小模型，避免并行线程首次加载模型。
        core.predict('预热文本。', model_kind=args.classifier)

        base_tasks = [(spec['id'], 'base', rows[spec['id']]['base_prompt'])
                      for spec in SPECS
                      if not rows[spec['id']].get('base_body')]
        print(f'base tasks: {len(base_tasks)}', flush=True)
        run_generation_phase(base_tasks, args.workers, 'base')
        score_rows(rows, 'base_body', 'base')

        if args.prepare_base_only:
            base_done = [row for row in rows.values() if row.get('base_scores')]
            print(json.dumps({'base_scored': len(base_done),
                              'classifier': args.classifier,
                              'triggered': [row['id'] for row in base_done if row.get('triggered')],
                              'data': str(DATA)}, ensure_ascii=False, indent=2))
            return

        if args.refresh_revisions:
            selected = {value.strip() for value in args.refresh_cases.split(',') if value.strip()}
            for spec in SPECS:
                row = rows[spec['id']]
                if not row.get('triggered') or (selected and spec['id'] not in selected):
                    continue
                for name in ('blind_prompt', 'feedback_prompt', 'blind_body', 'feedback_body',
                             'blind_scores', 'feedback_scores', 'blind_assessment', 'feedback_assessment',
                             'blind_seconds', 'feedback_seconds', 'blind_notice', 'feedback_notice'):
                    row.pop(name, None)
                row['done'] = False
            save_rows(rows)

        revision_tasks = []
        for spec in SPECS:
            row = rows[spec['id']]
            if not row.get('base_scores') or not row.get('triggered'):
                continue
            if not row.get('blind_prompt'):
                row['blind_prompt'] = build_blind_prompt(row['base_prompt'], row['base_body'], row['genre'])
            if not row.get('feedback_prompt'):
                row['feedback_prompt'] = core.build_revision_prompt(
                    row['base_prompt'], row['base_body'], row['base_scores'], row['genre'])
            if not row.get('blind_body'):
                revision_tasks.append((spec['id'], 'blind', row['blind_prompt']))
            if not row.get('feedback_body'):
                revision_tasks.append((spec['id'], 'feedback', row['feedback_prompt']))
        save_rows(rows)
        print(f'revision tasks: {len(revision_tasks)}', flush=True)
        run_generation_phase(revision_tasks, args.workers, 'revision')
        score_rows(rows, 'blind_body', 'blind')
        score_rows(rows, 'feedback_body', 'feedback')
        finalize_rows(rows)

    report = build_report(rows, args)
    if args.compare_old_report:
        old = json.loads((ROOT / args.compare_old_report).read_text(encoding='utf-8'))
        report['old_classifier_comparison'] = {
            'source': args.compare_old_report,
            'old_classifier': old['settings']['classifier'],
            'old_all_cases': old['all_cases'],
            'old_triggered_cases': old['triggered_cases'],
        }
    REPORT_JSON.parent.mkdir(exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    REPORT_MD.write_text(render_markdown(report), encoding='utf-8')
    print(json.dumps({k: report['all_cases'][k] for k in report['all_cases']}, ensure_ascii=False, indent=2))
    print(f'wrote {REPORT_JSON} and {REPORT_MD}')


if __name__ == '__main__':
    main()