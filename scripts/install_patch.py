"""Install just the optimized ML-PUD code into an existing checkout, keeping datasets.

Usage: python scripts/install_patch.py /path/to/ML-PUD-Phising-Url-Detection
"""
from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

FILES = (
    '.gitignore', 'README.md', 'pyproject.toml',
    'configs/models.json',
    'src/phishing/ml/feature_selection.py',
    'scripts/benchmark_ml.py',
    'scripts/train_everything.py',
    'scripts/analyze_benchmark.py',
    'tests/test_sklearn_compatibility.py',
    'docs/11_performance_and_comparison.md',
    'docs/12_release_notes.md',
    'src/phishing/ml/nlp.py',
    'src/phishing/ml/retrieval.py',
    'scripts/run_all.sh',
    'scripts/run_rtx3070.sh',
    'docs/13_transformers_rtx3070.md',
    'docs/14_ultimate.md',
    'scripts/run_ultimate.sh', 'scripts/download_extended.py', 'scripts/run_cuml_optional.sh',
    'src/phishing/ml/extended.py', 'src/phishing/ml/evaluation.py',
    'tests/test_extended.py',
    'scripts/run_evidence.sh', 'scripts/build_evidence.py', 'docs/15_evidence_benchmark.md',
    'configs/thursday.json', 'scripts/run_thursday.sh', 'scripts/thursday_benchmark.py',
    'scripts/thursday_report.py', 'docs/16_thursday.md', 'tests/test_thursday.py',
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path, help='existing ML-PUD Git checkout')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    dest = a.destination.expanduser().resolve()
    if not dest.is_dir() or not (dest / 'src/phishing/ml').is_dir():
        p.error('Destination must be an existing ML-PUD checkout containing src/phishing/ml')
    if root == dest:
        p.error('Destination is already the updated source')
    backup = dest / '.backup_ml_pud' / datetime.now().strftime('%Y%m%d_%H%M%S')
    copied = 0
    for item in FILES:
        source = root / item
        target = dest / item
        if not source.is_file():
            raise FileNotFoundError(source)
        if target.is_file() and target.read_bytes() == source.read_bytes():
            print('UNCHANGED', item)
            continue
        print('UPDATE', item)
        if not a.dry_run:
            if target.is_file():
                original = backup / item
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, original)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        copied += 1
    print('Modified:', copied, 'Backup:', backup if not a.dry_run else '(dry-run)')
    print('Local data/, results/, models/, .venv/ and .git/ were NOT modified.')


if __name__ == '__main__':
    main()
