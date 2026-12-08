"""One-command ML-PUD campaign: local ingestion, split/model experiments, evidence, optional final holdout."""
import argparse
import fcntl
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['smoke', 'fast', 'standard', 'full'], default='fast')
    p.add_argument('--demo', action='store_true')
    p.add_argument('--samples', type=int, default=600)
    p.add_argument('--dataset', nargs='+', default=['all'])
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--jobs', type=int, default=0, help='0 = auto, up to 8 workers')
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--seeds', nargs='+', default=None)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--encoder-checkpoint', type=Path)
    p.add_argument('--llm-checkpoint', type=Path)
    p.add_argument('--download-weights', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--pretrained-batch', type=int, default=8)
    p.add_argument('--prompt-batch', type=int, default=2)
    p.add_argument('--pretrained-length', type=int, default=128)
    p.add_argument('--encoder-revision', default='main')
    p.add_argument('--llm-revision', default='main')
    p.add_argument('--extended', action='store_true')
    p.add_argument('--extended-checkpoints', type=Path)
    p.add_argument('--extended-models', nargs='+')
    p.add_argument('--skip-pretrained', action='store_true')
    p.add_argument('--allow-partial-data', action='store_true')
    p.add_argument('--gpu-trees', action='store_true', help='Enable GPU for XGBoost/CatBoost (auto on CUDA)')
    p.add_argument('--no-gpu-trees', action='store_true')
    p.add_argument('--gpu-lightgbm', action='store_true', help='Enable GPU LightGBM if installed with GPU backend')
    p.add_argument('--exhaustive', '--factorial', action='store_true')
    p.add_argument('--stages', nargs='+')
    p.add_argument('--strategies', nargs='+')
    p.add_argument('--max-runs-per-stage', type=int, default=0)
    p.add_argument('--max-train', type=int, default=0)
    p.add_argument('--min-free-gib', type=float, default=2)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--storage', choices=['metrics_only', 'research', 'full'], default='metrics_only')
    p.add_argument('--no-save-models', action='store_true')
    p.add_argument('--explain', nargs='+', choices=['permutation', 'shap', 'lime'], default=['permutation'])
    p.add_argument('--reserve-final', action='store_true')
    p.add_argument('--output', type=Path)
    p.add_argument('--final-confirmation', action='store_true')
    a = p.parse_args()
    if a.jobs == 0:
        a.jobs = max(1, min(8, os.cpu_count() or 4))
    auto_device = a.device == 'auto'
    if auto_device:
        try:
            import torch
            a.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except ImportError:
            a.device = 'cpu'
        print(f'[DEVICE] Auto-selected {a.device}')
    if a.no_gpu_trees and a.gpu_trees:
        p.error('--gpu-trees and --no-gpu-trees cannot be combined')
    # XGBoost/CatBoost GPU may work even when installed PyTorch is CPU-only.
    has_nvidia = False
    if auto_device or a.gpu_trees:
        try:
            probe = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=5)
            has_nvidia = probe.returncode == 0 and 'GPU' in probe.stdout
        except (OSError, subprocess.TimeoutExpired):
            pass
    if (a.device == 'cuda' or (auto_device and has_nvidia)) and not a.no_gpu_trees:
        a.gpu_trees = True
    print(f'[ACCELERATION] torch={a.device}, gpu_trees={a.gpu_trees}, lightgbm_gpu={a.gpu_lightgbm}, cpu_jobs={a.jobs}')
    # No nested OpenBLAS/MKL parallel pools while other models train.
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    if a.seeds is None:
        a.seeds = ['42','123','2026'] if a.mode=='full' else ['42']
    if a.final_confirmation and (not a.reserve_final or a.demo):
        p.error('Final confirmation requires real data and --reserve-final')
    if a.demo and a.reserve_final:
        p.error('Reserved official confirmation requires real PhreshPhish')
    if a.max_runs_per_stage < 0 or a.max_train < 0 or min(a.jobs, a.epochs, a.trials, a.folds - 1, a.pretrained_batch, a.pretrained_length, a.prompt_batch) < 1:
        p.error('Invalid budgets')
    if a.mode == 'smoke' and (not a.demo):
        print('[NOTE] Smoke mode on real data; only selected experiments will run')
    os.chdir(ROOT)
    out = (a.output or ROOT / ('results/demo' if a.demo else 'results/benchmark_gpu')).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'campaign.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another campaign uses this output directory') from None
        return run(a, out)

def run(a, out):
    from phishing.ml.canonical import MODELS
    from phishing.ml.deep import DEEP_MODELS
    from phishing.ml.nlp import NLP_MODELS, PRETRAINED_MODELS
    from phishing.ml.registry import sha256_file
    import torch
    if a.device == 'cuda' and (not a.dry_run) and (not torch.cuda.is_available()):
        raise SystemExit('CUDA unavailable. Install compatible PyTorch or choose --device cpu.')
    if not a.dry_run and (not a.skip_pretrained) and (a.mode != 'smoke'):
        if a.download_weights:
            from huggingface_hub import snapshot_download
            if a.encoder_checkpoint is None:
                a.encoder_checkpoint = Path(snapshot_download('distilbert/distilbert-base-uncased', revision=a.encoder_revision, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
            if a.llm_checkpoint is None:
                a.llm_checkpoint = Path(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', revision=a.llm_revision, allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model']))
        if any((x is None or not x.is_dir() for x in (a.encoder_checkpoint, a.llm_checkpoint))):
            raise SystemExit('Provide local --encoder-checkpoint and --llm-checkpoint or --download-weights. To omit pretrained models explicitly use --skip-pretrained.')
    dataset = ['synthetic'] if a.demo else a.dataset
    command = [sys.executable, 'scripts/prepare_data.py', *(['--demo', '--samples', str(a.samples)] if a.demo else ['--dataset', *dataset, *(['--require-all'] if not a.allow_partial_data else [])])]
    subprocess.run(command, check=True)
    classical = list(MODELS)
    text = list(NLP_MODELS)
    deep = list(DEEP_MODELS)
    pretrained = [] if a.skip_pretrained or a.mode == 'smoke' else list(PRETRAINED_MODELS) + ['Q01', 'Q02', 'Q03']
    all_models = classical + text + deep + ['Q00'] + pretrained
    representative = a.strategies or ['S02', 'S06']
    all_splits = a.strategies or ['all']
    variants = []
    wide = []
    if a.mode == 'full':
        representative = all_splits
        variants = ['--ratios', '50-25-25', '60-20-20', '70-15-15', '80-10-10', '90-5-5', '--outer-folds', '3', '5', '10', '--overlap', 'independent', 'allowed']
        wide = ['--k', '5', '10', '15', '20', '25', '30', '--vocabulary-sizes', '1000', '5000', '10000', '25000', '50000', '--hashing-dimensions', '1024', '4096', '16384', '65536', '--svd-components', '32', '64', '128', '256']
    if a.mode == 'smoke':
        stages = {'smoke_models': ['--strategies', *representative, '--cleaning', 'raw', '--models', 'M00', 'M01', 'M05', 'N00', 'D00', 'Q00'], 'smoke_features': ['--strategies', 'S06', '--cleaning', 'deduplicated', '--models', 'M01', '--selection', 'F00', 'F01', 'F14', 'F24', '--representations', 'R01', 'R07', '--k', '5', '--vocabulary-sizes', '1000'], 'smoke_optimization': ['--strategies', 'S06', '--cleaning', 'deduplicated', '--models', 'M01', '--methods', 'H00', 'H03', 'H07'], 'smoke_balance': ['--strategies', 'S06', '--cleaning', 'raw', '--models', 'M01', '--balance', 'B00', 'B01', 'B03', 'B05', 'B18', 'B19'], 'smoke_learning': ['--strategies', 'S06', '--cleaning', 'raw', '--models', 'M01', '--learning', 'L00', 'L06', '--sampling', 'P02'], 'smoke_diagnostics': ['--strategies', 'S06', '--cleaning', 'raw', '--models', 'M01', '--diagnostics', '--explain', *a.explain, '--measure-size', '--storage', 'full']}
    elif a.mode == 'fast':
        # Short, useful comparisons; no cartesian explosion of all settings.
        stages = {
            'baseline_fast': ['--strategies', *representative, '--cleaning', 'deduplicated', '--models', *classical, *text, *deep, 'Q00', *pretrained],
            'features_fast': ['--strategies', 'S06', '--cleaning', 'deduplicated', '--models', 'M01', 'M05', 'M13', 'M15', '--selection', 'F00', 'F13', 'F14', 'F15', 'F17', 'F21', '--k', '10'],
            'representations_fast': ['--strategies', 'S06', '--cleaning', 'deduplicated', '--models', 'M01', 'M08', 'M13', 'M14', '--representations', 'R01', 'R07', 'R17', '--vocabulary-sizes', '2000'],
            'optimization_fast': ['--strategies', 'S06', '--cleaning', 'deduplicated', '--models', 'M01', 'M05', 'M13', 'M15', '--methods', 'H00', 'H03', 'H07'],
            'learning_fast': ['--strategies', 'S06', '--cleaning', 'deduplicated', '--models', 'M01', 'M05', 'M13', '--learning', 'L00', 'L06', '--sampling', 'P00', 'P02'],
            'balance_fast': ['--strategies', 'S06', '--cleaning', 'deduplicated', '--models', 'M01', 'M13', '--balance', 'B00', 'B01', 'B18', 'B19'],
        }
    else:
        stages = {'baseline_all_models': ['--strategies', *all_splits, '--cleaning', 'all', '--models', *all_models, *variants], 'features_selection': ['--strategies', *representative, '--cleaning', 'all', '--models', *classical, '--selection', 'all', '--k', '5', '10', '15', '20', '25', '30', *variants], 'representations': ['--strategies', *representative, '--cleaning', 'all', '--models', *classical, '--representations', 'all', *wide, *variants], 'optimization': ['--strategies', *representative, '--cleaning', 'all', '--models', *classical, '--methods', 'all', *variants], 'learning_sampling': ['--strategies', *representative, '--cleaning', 'all', '--models', *all_models, '--learning', 'all', '--sampling', 'all', *variants], 'imbalance': ['--strategies', *representative, '--cleaning', 'all', '--models', *all_models, '--balance', 'all', *variants], 'diagnostics': ['--strategies', *representative, '--cleaning', 'all', '--models', *classical, *text, *deep, 'Q00', '--diagnostics', '--explain', *a.explain, '--measure-size', *variants]}
        if a.mode == 'full':
            for budget, folds, metric in __import__('itertools').product([10, 30, 50, 100], [3, 5], ['f1', 'f2', 'balanced_accuracy', 'roc_auc', 'average_precision', 'mcc']):
                stages[f'optimization_{budget}_{folds}_{metric}'] = ['--strategies', *representative, '--cleaning', 'all', '--models', *classical, '--methods', 'H03', 'H05', 'H06', 'H07', 'H08', 'H09', 'H10', '--trials', str(budget), '--folds', str(folds), '--scoring', metric, *variants]
        if a.exhaustive:
            stages['factorial_classical'] = ['--strategies', *all_splits, '--cleaning', 'all', '--models', *classical, '--representations', 'all', '--selection', 'all', '--methods', 'all', '--learning', 'all', '--sampling', 'all', '--balance', 'all', *wide, *variants]
    if a.extended:
        from phishing.ml.extended import EXTENDED_MODELS
        mids = a.extended_models or list(EXTENDED_MODELS)
        if set(mids) - set(EXTENDED_MODELS):
            raise SystemExit('Unknown extended model IDs')
        stages['extended'] = ['--strategies', *representative, '--cleaning', 'all' if a.mode in {'standard', 'full'} else 'deduplicated', '--models', *mids, *variants]
    if a.mode != 'smoke' and pretrained:
        stages['transformers'] = ['--strategies', *representative, '--cleaning', 'deduplicated', '--models', *pretrained]
        if not a.stages:
            stages.pop('transformers')  # already included in baseline
    if a.stages:
        unknown = set(a.stages) - set(stages)
        if unknown:
            raise SystemExit(f'Unknown stages {unknown}; available {list(stages)}')
        stages = {n: stages[n] for n in a.stages}
    common = ['--dataset', *dataset, '--output', str(out), '--jobs', str(a.jobs), '--device', a.device, '--seeds', *a.seeds, '--sampling-seeds', *a.seeds, '--epochs', str(a.epochs), '--pretrained-batch', str(a.pretrained_batch), '--pretrained-length', str(a.pretrained_length), '--prompt-batch', str(a.prompt_batch), '--trials', str(a.trials), '--folds', str(a.folds), '--storage', a.storage, '--max-runs', str(a.max_runs_per_stage), '--max-train', str(a.max_train), '--min-free-gib', str(a.min_free_gib), '--allow-subsampling', '--recover-dead']
    if a.gpu_trees:
        common += ['--gpu-trees']
    if a.gpu_lightgbm:
        common += ['--gpu-lightgbm']
    if a.reserve_final:
        common += ['--reserve-final', 'phreshphish']
    if a.extended_checkpoints:
        common += ['--extended-checkpoints', str(a.extended_checkpoints.resolve())]
    if a.encoder_checkpoint:
        common += ['--encoder-checkpoint', str(a.encoder_checkpoint.resolve())]
    if a.llm_checkpoint:
        common += ['--llm-checkpoint', str(a.llm_checkpoint.resolve())]
    if a.dry_run:
        common += ['--dry-run']
    manifest = {'arguments': vars(a), 'catalog': 'canonical-v3', 'data_kind': 'synthetic' if a.demo else 'real', 'datasets': {}, 'commands': {}, 'runtime': {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    for path in sorted((ROOT / 'data/interim').glob('*.csv')):
        if path.stem.endswith('_rejected') or (path.stem == 'synthetic') != a.demo:
            continue
        manifest['datasets'][path.stem] = {'path': str(path.relative_to(ROOT)), 'sha256': sha256_file(path)}
    for name, args in stages.items():
        manifest['commands'][name] = [sys.executable, '-u', 'scripts/benchmark_ml.py', *common, *args]
    stamp = time.strftime('%Y%m%d_%H%M%S')
    logdir = out / 'campaigns' / stamp
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / 'campaign_manifest.json').write_text(json.dumps(manifest, indent=2, default=str))
    (out / 'campaign_manifest.json').write_text(json.dumps(manifest, indent=2, default=str))
    with (logdir / 'environment.txt').open('w') as f:
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=f, check=True)
    with (logdir / 'git_revision.txt').open('w') as f:
        subprocess.run(['git', 'rev-parse', 'HEAD'], stdout=f, stderr=subprocess.DEVNULL, check=False)
        subprocess.run(['git', 'status', '--porcelain'], stdout=f, stderr=subprocess.DEVNULL, check=False)
    failures = []
    finished = []
    for name, cmd in manifest['commands'].items():
        print('[CAMPAIGN]', name, flush=True)
        with (logdir / f'{name}.log').open('w') as log:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
                try:
                    for line in proc.stdout:
                        print(line, end='', flush=True)
                        log.write(line)
                        log.flush()
                    code = proc.wait()
                except KeyboardInterrupt:
                    proc.send_signal(__import__('signal').SIGINT)
                    proc.wait()
                    raise
        if code:
            failures.append({'stage': name, 'returncode': code})
        else:
            finished.append(name)
        (out / 'campaign_status.json').write_text(json.dumps({'completed_stages': finished, 'failed_stages': failures, 'run_limit': a.max_runs_per_stage, 'dry_run': a.dry_run}, indent=2))
    if not a.dry_run:
        code = subprocess.call([sys.executable, 'scripts/analyze_benchmark.py', '--input', str(out), '--output', str(out / 'analysis'), '--kind', manifest['data_kind']])
        if code:
            failures.append({'stage': 'analysis', 'returncode': code})
        if a.final_confirmation and (not failures):
            code = subprocess.call([sys.executable, 'scripts/final_confirmation.py', '--input', str(out), '--jobs', str(a.jobs)])
            if code:
                failures.append({'stage': 'final_confirmation', 'returncode': code})
    (out / 'campaign_status.json').write_text(json.dumps({'completed_stages': finished, 'failed_stages': failures, 'run_limit': a.max_runs_per_stage, 'dry_run': a.dry_run}, indent=2))
    print('[DONE]', out, 'failures', failures)
    return int(bool(failures))
if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
