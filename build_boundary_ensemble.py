"""Create the fixed equal-weight three-seed ensemble and its acceptance record."""
import json
from pathlib import Path

import numpy as np

import core
import train_calibrate as tc
from evaluate_boundary_models import load_sets

ROOT = Path(__file__).resolve().parent
ENSEMBLE = 'rbt3_calib_boundary_ensemble'
MEMBERS = ['rbt3_calib_boundary_ftg3', 'rbt3_calib_boundary_ftg3_s43', 'rbt3_calib_boundary_ftg3_s44']


def main():
    path = ROOT / 'reports' / 'boundary_comparison.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    if not all(name in report['models'] for name in MEMBERS):
        raise ValueError('All three seed evaluations must exist before creating the ensemble')
    sets = load_sets()
    result = {}
    for set_name, docs in sets.items():
        blocks = [report['models'][name][set_name] for name in MEMBERS]
        for block in blocks[1:]:
            assert [p['id'] for p in block['predictions']] == [p['id'] for p in blocks[0]['predictions']]
        probabilities = []
        for block in blocks:
            probabilities.append(np.asarray([[p['scores'][g] for g in core.GENRES] for p in block['predictions']]))
        probs = np.mean(probabilities, axis=0)
        indices = np.asarray([core.GENRES.index(doc['label']) for doc in docs])
        details = []
        for source, p in zip(blocks[0]['predictions'], probs):
            details.append({'id': source['id'], 'work_id': source['work_id'], 'title': source['title'],
                            'true': source['true'], 'predicted': core.GENRES[int(np.argmax(p))],
                            'scores': dict(zip(core.GENRES, map(float, p))), 'chars': source['chars']})
        result[set_name] = {'metrics': tc.summarize(probs, indices, docs), 'predictions': details}
        if set_name == 'boundary_test':
            groups = {}
            for group, prefix in [('campus_mystery', 'cm_'), ('campus_control', 'cc_'), ('xianxia', 'xx_')]:
                positions = [i for i, doc in enumerate(docs) if doc['id'].startswith(prefix)]
                groups[group] = tc.summarize(probs[positions], indices[positions], [docs[i] for i in positions])
                groups[group]['mean_target_probability'] = float(probs[positions, indices[positions]].mean())
            result[set_name]['groups'] = groups
    report['models'][ENSEMBLE] = result
    report['ensemble_policy'] = {'kind': ENSEMBLE, 'members': MEMBERS, 'weights': [1/3] * 3,
                                 'aggregation': 'arithmetic mean of member T=1 window-mean probabilities',
                                 'test_labels_used_for_weighting': False}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    model_dir = ROOT / 'models' / ENSEMBLE
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / 'ensemble.json').write_text(json.dumps({
        'type': 'equal_weight_rbt3_ensemble', 'members': MEMBERS, 'weights': [1/3] * 3,
        'seeds': [42, 43, 44], 'labels': core.GENRES,
        'member_recipe': {'init_from': 'rbt3_calib_bal', 'epochs': 2, 'learning_rate': 1e-5,
                          'coverage': 'sections', 'class_balanced_loss': True,
                          'training_data': 'data/calib_boundary_train_g3.json'},
        'aggregation': 'mean of member probabilities, each member uses T=1 and sliding-window mean',
        'validation_policy': 'No test-label weighting; fixed original and new acceptance blocks.'
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    calibration_path = ROOT / 'models' / core.CALIBRATION_FILE
    calibration = json.loads(calibration_path.read_text(encoding='utf-8'))
    original_real = result['original_real_test']['metrics']
    original_gen = result['original_generated_test']['metrics']
    calibration['models'][ENSEMBLE] = {
        'temperature': 1.0, 'calibrated': True, 'label': '校准概率',
        'note': '三随机种子等权 RBT3 的领域适配校准概率；校园悬疑与仙侠难例经全文分段训练。概率仅表示题材倾向，不代表文学质量或正确率。',
        'novel_accuracy': original_real['accuracy'], 'novel_work_accuracy': original_real['work_level']['accuracy'],
        'novel_macro_f1': original_real['macro_f1'], 'novel_ece_15bin': original_real['ece_15bin'],
        'generated_accuracy': original_gen['accuracy'], 'generated_macro_f1': original_gen['macro_f1'],
        'generated_ece_15bin': original_gen['ece_15bin'],
        'boundary_accuracy': result['boundary_test']['metrics']['accuracy'],
        'boundary_ece_15bin': result['boundary_test']['metrics']['ece_15bin'],
        'large_model_first_draft_accuracy': result['large_model_first_drafts']['metrics']['accuracy'],
        'members': MEMBERS,
        'data': {'original_real_test': len(sets['original_real_test']),
                 'original_generated_test': len(sets['original_generated_test']),
                 'boundary_generated_test': len(sets['boundary_test']),
                 'boundary_real_test': len(sets['boundary_real_test']),
                 'large_model_first_drafts': len(sets['large_model_first_drafts'])}
    }
    calibration_path.write_text(json.dumps(calibration, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, block in result.items():
        print(name, round(block['metrics']['accuracy'], 4), round(block['metrics']['macro_f1'], 4))


if __name__ == '__main__':
    main()
