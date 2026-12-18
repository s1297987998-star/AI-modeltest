"""Apply the explicit development review; never imply user/human confirmation.

reports/boundary_review.json maps every id to {verdict, note}. Only accepted rows
are copied to training/test blocks. Rejected rows stay in the raw corpus for audit.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from boundary_training_specs import SPECS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'boundary_corpus.json'
REVIEW = ROOT / 'reports' / 'boundary_review.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    rows = json.loads(DATA.read_text(encoding='utf-8'))
    review_data = json.loads(REVIEW.read_text(encoding='utf-8'))
    accepted = set(review_data.get('accepted_ids', []))
    rejected = set(review_data.get('rejected_ids', []))
    if accepted & rejected:
        raise ValueError('An id cannot be both accepted and rejected')
    if accepted | rejected != {r['id'] for r in SPECS}:
        raise ValueError('Every generated boundary chapter must be explicitly reviewed')
    reviews = {rid: {'verdict': 'accepted' if rid in accepted else 'rejected',
                     'note': review_data.get('notes', {}).get(rid, '')}
               for rid in accepted | rejected}
    ids = {r['id'] for r in SPECS}
    if set(reviews) != ids:
        raise ValueError(f'Review coverage mismatch: missing={sorted(ids-set(reviews))}, extra={sorted(set(reviews)-ids)}')
    counts = Counter()
    for row in rows:
        review = reviews[row['id']]
        verdict = review['verdict']
        if verdict not in ('accepted', 'rejected'):
            raise ValueError(f"Unknown verdict for {row['id']}: {verdict}")
        if row['chars'] < 1000 and verdict == 'accepted':
            raise ValueError(f"Cannot accept short row {row['id']}")
        row['review_status'] = verdict
        row['review_note'] = review.get('note', '')
        row['label_status'] = 'development_reviewed_not_human_confirmed'
        counts[(row['split'], row['group'], verdict)] += 1
    if len({r['text'].strip() for r in rows}) != len(rows):
        raise ValueError('Duplicate generated chapter text')
    print(json.dumps({f'{split}/{group}/{verdict}': n for (split, group, verdict), n in sorted(counts.items())},
                     ensure_ascii=False, indent=2))
    if not args.dry_run:
        DATA.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
