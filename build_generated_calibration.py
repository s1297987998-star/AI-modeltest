"""Generate style-matched calibration and test chapters with the app's own generator.

Why: the classifier is used to score chapters written by this project's generator,
but the only labelled corpus is 1900s Wikisource fiction. Probability calibration
fit on that corpus does not transfer to modern generated chapters. This script
therefore produces chapters with the same model, system prompt, and length budget
as the app, split into calibration works (used to fit temperature) and test works
(never used for fitting).

Labels come from the generation specification, so they still need a human read:
`reports/generated_calibration_review.csv` is the sheet to confirm or correct them.

Usage (resumable; existing chapters are kept):
    .\\.venv\\Scripts\\python.exe build_generated_calibration.py
    .\\.venv\\Scripts\\python.exe build_generated_calibration.py --model LongCat-2.0
"""
import argparse
import csv
import json
import time
from pathlib import Path

import core

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'generated_calibration.json'
REVIEW = ROOT / 'reports' / 'generated_calibration_review.csv'
TARGET_CHARS = 1300

SPECS = [
    # ---- calibration works: used to fit temperature ----
    {'id': 'gen-campus-01', 'work_id': 'gen-campus-a', 'genre': '校园', 'split': 'cal', 'title': '复读班的九月',
     'premise': '高三复读班里，成绩一直第一的女生在第一次月考被新来的男生超过，两人从对手变成互相扶持。',
     'chapter': '第一次月考成绩公布后的晚自习，主角在教室外的走廊遇见对手，冲突升级又意外缓和。',
     'style': '现代校园写实，克制细腻，重视心理描写与细节'},
    {'id': 'gen-campus-02', 'work_id': 'gen-campus-b', 'genre': '校园', 'split': 'cal', 'title': '社团招新日',
     'premise': '大二学生接手濒临解散的文学社，在招新日为凑齐人数四处奔走。',
     'chapter': '招新日当天，社团摊位被隔壁电竞社抢走人流，主角用一场即兴朗读留住三名新生。',
     'style': '现代大学校园，轻快幽默，对话密集'},
    {'id': 'gen-suspense-01', 'work_id': 'gen-suspense-a', 'genre': '悬疑', 'split': 'cal', 'title': '旧宅第七夜',
     'premise': '刑警接手一桩旧宅失踪案，屋主每晚在同一时刻听到楼上有脚步声。',
     'chapter': '主角第三次进入旧宅取证，在阁楼发现被封死的门与一枚不属于屋主的钥匙。',
     'style': '现代刑侦悬疑，冷静克制，重视物证与推理'},
    {'id': 'gen-suspense-02', 'work_id': 'gen-suspense-b', 'genre': '悬疑', 'split': 'cal', 'title': '雨夜目击者',
     'premise': '雨夜车祸的唯一目击者证词前后矛盾，交警与记者同时追查真相。',
     'chapter': '主角再次询问目击者，对方的手机里出现一段被删除的行车记录。',
     'style': '现代都市悬疑，多视角，节奏紧凑'},
    {'id': 'gen-scifi-01', 'work_id': 'gen-scifi-a', 'genre': '科幻', 'split': 'cal', 'title': '轨道站失压',
     'premise': '近地轨道空间站突发失压，值班工程师必须在氧气耗尽前找到泄漏点。',
     'chapter': '主角带着检修无人机穿过封闭舱段，发现泄漏来自一段被改写的维护日志。',
     'style': '硬科幻，重视技术细节与操作流程'},
    {'id': 'gen-scifi-02', 'work_id': 'gen-scifi-b', 'genre': '科幻', 'split': 'cal', 'title': '记忆备份',
     'premise': '城市允许居民每月备份记忆，一名修复师发现客户的备份里多出一段不属于他的记忆。',
     'chapter': '主角在修复舱里逐帧调取那段多出的记忆，看到一场尚未发生的爆炸。',
     'style': '赛博朋克悬疑，冷色调，信息密度高'},
    {'id': 'gen-xianxia-01', 'work_id': 'gen-xianxia-a', 'genre': '仙侠', 'split': 'cal', 'title': '外门试炼',
     'premise': '外门弟子在宗门试炼中被同门设计，落入禁地后偶得上古残卷。',
     'chapter': '试炼第三关，主角在断崖边被推落，禁地深处的石碑自行亮起。',
     'style': '传统仙侠，重视境界体系与宗门规矩'},
    {'id': 'gen-xianxia-02', 'work_id': 'gen-xianxia-b', 'genre': '仙侠', 'split': 'cal', 'title': '剑冢夜雨',
     'premise': '守冢弟子在剑冢守了十年，某夜一柄断剑认主，引来魔道追杀。',
     'chapter': '雨夜，主角在剑冢深处与魔道修士第一次交手，断剑显出真正的剑意。',
     'style': '古典仙侠，写意，重视剑意与心境'},
    # ---- test works: never used for fitting temperature ----
    {'id': 'gen-campus-03', 'work_id': 'gen-campus-c', 'genre': '校园', 'split': 'test', 'title': '转学生的座位',
     'premise': '转学生被安排在教室最后一排，同桌是全班公认的怪人。',
     'chapter': '开学第二周，主角发现自己课桌里每天多出一份手写笔记。',
     'style': '现代高中校园，温暖治愈'},
    {'id': 'gen-campus-04', 'work_id': 'gen-campus-d', 'genre': '校园', 'split': 'test', 'title': '宿舍熄灯后',
     'premise': '四人宿舍因为保研名额闹翻，主角夹在中间。',
     'chapter': '熄灯后的一场争吵，让隐藏一学期的秘密被摊在桌上。',
     'style': '现代大学宿舍，现实冲突，对话为主'},
    {'id': 'gen-suspense-03', 'work_id': 'gen-suspense-c', 'genre': '悬疑', 'split': 'test', 'title': '第九通电话',
     'premise': '接线员连续八晚接到同一个号码的无声来电，第九晚对方说出了她的名字。',
     'chapter': '主角查到这个号码的登记人已于三年前死亡，决定独自前往登记地址。',
     'style': '都市心理悬疑，压抑氛围'},
    {'id': 'gen-suspense-04', 'work_id': 'gen-suspense-d', 'genre': '悬疑', 'split': 'test', 'title': '库房里的第三个人',
     'premise': '仓库监控显示两人进入，报警记录却是三人。',
     'chapter': '主角复看监控，在货架阴影里发现一个始终没有抬头的影子。',
     'style': '本格推理，重视线索公平性'},
    {'id': 'gen-scifi-03', 'work_id': 'gen-scifi-c', 'genre': '科幻', 'split': 'test', 'title': '火星第七次播种',
     'premise': '火星温室第七次播种失败，农艺师怀疑有人故意污染土壤。',
     'chapter': '主角在取样时发现温控系统被人为调低了两度，日志权限却指向自己。',
     'style': '近未来殖民科幻，务实细节'},
    {'id': 'gen-scifi-04', 'work_id': 'gen-scifi-d', 'genre': '科幻', 'split': 'test', 'title': '训练集之外',
     'premise': '一名数据标注员发现自己标注的语料正在被用来训练一个不该存在的模型。',
     'chapter': '主角在深夜的标注后台看到一条自己从未标注过的样本。',
     'style': '人工智能题材，冷峻，技术氛围'},
    {'id': 'gen-xianxia-03', 'work_id': 'gen-xianxia-c', 'genre': '仙侠', 'split': 'test', 'title': '丹房失火',
     'premise': '炼丹学徒在一次炸炉事故后被指认为纵火者。',
     'chapter': '主角在废墟里找到半枚不属于丹房的符箓，决定夜探执法堂。',
     'style': '宗门仙侠，悬疑线索，重视门派斗争'},
    {'id': 'gen-xianxia-04', 'work_id': 'gen-xianxia-d', 'genre': '仙侠', 'split': 'test', 'title': '雷劫前的三日',
     'premise': '散修在渡劫前三天被旧友找上门，索要一株救命灵草。',
     'chapter': '主角在洞府外与旧友对峙，天边雷云已经开始聚拢。',
     'style': '散修仙侠，苍凉，重视人情与因果'},
]


def build_prompt(spec):
    return (
        '【当前作品资料】\n'
        f'题材：{spec["genre"]}\n风格：{spec["style"]}\n作品名：{spec["title"]}\n'
        f'一句话设定：{spec["premise"]}\n\n'
        f'【本章任务】\n第一章：{spec["chapter"]}\n\n'
        '【叙述方式】\n第三人称限制视角，用场景、对话和动作推进，避免梗概式叙述。\n\n'
        f'执行要求：请写完整章节正文，目标约{TARGET_CHARS}个非空白字符，至少{TARGET_CHARS}字。'
        '通过人物行动、对话、场景变化和冲突推进充分展开，不要用梗概代替正文，不要重复凑字。只输出正文。'
    )


def load_existing():
    if not OUT.exists():
        return {}
    rows = json.loads(OUT.read_text(encoding='utf-8'))
    return {row['id']: row for row in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='LongCat-2.5')
    parser.add_argument('--retries', type=int, default=2)
    args = parser.parse_args()
    key = core.configured_api_key()
    if not key:
        raise SystemExit('未配置 LONGCAT_API_KEY，无法生成校准文本。')

    rows = load_existing()
    for spec in SPECS:
        if spec['id'] in rows and len(rows[spec['id']]['text']) >= 600:
            print(f"skip {spec['id']} ({len(rows[spec['id']]['text'])} chars)")
            continue
        prompt = build_prompt(spec)
        body, error = '', ''
        for attempt in range(args.retries + 1):
            try:
                body = core.chat(key, args.model, prompt, max_tokens=6000)
            except Exception as exc:  # network/API failures are reported per item
                error, body = str(exc), ''
                time.sleep(3)
                continue
            # One continuation pass, mirroring core.generate_chapter's padding behaviour.
            missing = TARGET_CHARS - core.text_length(body)
            if missing > 0:
                try:
                    addition = core.chat(key, args.model,
                                         prompt + f'\n\n以下是已写正文：\n{body}\n'
                                                  f'请紧接最后一句继续展开至少{missing}字，保持人物与时间线一致，'
                                                  '不重复前文，不输出说明或标题。', max_tokens=6000)
                    body = body + '\n\n' + addition
                except Exception as exc:
                    error = str(exc)
            if core.text_length(body) >= TARGET_CHARS * 0.6:
                break
        if not body:
            print(f"FAIL {spec['id']}: {error}")
            continue
        rows[spec['id']] = {
            **spec, 'text': body, 'requested_chars': TARGET_CHARS,
            'actual_chars': core.text_length(body), 'model': args.model,
            'prompt': prompt, 'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'label_status': 'auto_from_generation_spec_pending_human_review',
            'note': '与 app 生成器同模型、同系统提示、同字数预算；标签来自生成设定，需人工复核。',
        }
        print(f"ok   {spec['id']} {core.text_length(body)} chars", flush=True)
        OUT.write_text(json.dumps(list(rows.values()), ensure_ascii=False, indent=2), encoding='utf-8')

    ordered = [rows[s['id']] for s in SPECS if s['id'] in rows]
    OUT.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding='utf-8')
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['id', 'split', 'spec_genre', 'chars', 'preview_180', 'confirmed_genre', 'verdict'])
        for row in ordered:
            writer.writerow([row['id'], row['split'], row['genre'], row['actual_chars'],
                             row['text'][:180].replace('\n', ' '), row['genre'], ''])
    print(f'saved {len(ordered)} chapters -> {OUT}')
    print(f'review sheet -> {REVIEW}')


if __name__ == '__main__':
    main()