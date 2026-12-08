"""Canonical offline ML-PUD benchmark: reproducible partitions and model-level resume."""
import argparse, itertools, json, hashlib, platform, time, sys, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from phishing.ml.canonical import MODELS, build_model
from phishing.ml.protocols import outer_protocol
from phishing.ml.deep import DEEP_MODELS, CharacterClassifier
from phishing.ml.nlp import NLP_MODELS, PRETRAINED_MODELS, make_nlp_pipeline, make_pretrained_pipeline
from phishing.ml.extended import EXTENDED_MODELS, HF_MODELS, OLLAMA_MODELS, ExtendedHFClassifier, OllamaClassifier, ollama_request
from phishing.ml.retrieval import RetrievalClassifier, PromptClassifier
from phishing.ml.balance import BALANCE
from phishing.ml.optimization.optimizer import optimize_model
from phishing.ml.optimization.cross_validation import build_internal_cv
from phishing.ml.learning import load_learning_configurations, load_sampling_policies, prepare_learning_partitions
from phishing.ml.learning.planning import LearningExperiment
from phishing.ml.learning.fingerprints import build_learning_fingerprints, partition_fingerprint
from phishing.ml.registry import ExperimentRegistry, fingerprint, sha256_file
from phishing.ml.optimization.search_spaces import RESOURCE_PARAMETERS, CONTINUOUS_SPACES
from phishing.features import FEATURE_NAMES, extract_features
from phishing.ml.evaluation import scores, choose_threshold, evaluate
from phishing.ml.metrics import select_threshold, tpr_at_fpr
from phishing.ml.resource_monitor import ResourceMonitor
from phishing.psl import BACKEND
ROOT = Path(__file__).resolve().parents[1]
EXTRA = {'Q00': 'TF-IDF retrieval classifier', 'Q01': 'LLM zero-shot constrained scoring', 'Q02': 'LLM few-shot constrained scoring', 'Q03': 'Retrieval augmented LLM scoring'}

def read(name):
    return json.loads((ROOT / 'configs' / name).read_text())

def pick(options, values):
    if values == ['all']:
        return list(options)
    if not set(values) <= set(options):
        raise ValueError(f'Unknown IDs: {set(values) - set(options)}')
    return list(dict.fromkeys(values))

def atomic(path, obj):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False))
    tmp.replace(path)

def jsonl(path, obj):
    with path.open('a') as f:
        f.write(json.dumps(obj, default=str) + '\n')

def describe_manifest(m):
    parts = {k: m[m.split.eq(k)] for k in ['train', 'validation', 'test']}
    result = {}
    for k, d in parts.items():
        result.update({f'{k}_rows': len(d), f'{k}_phishing_ratio': float(d.label.mean()), f'{k}_unique_domains': int(d.domain_group.nunique())})
    for (a, x), (b, y) in itertools.combinations(parts.items(), 2):
        for col in ['url_hash', 'domain_group', 'hostname']:
            result[f'{a}_{b}_{col}_overlap'] = len(set(x[col]) & set(y[col]))
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key, default in [('dataset', ['all']), ('cleaning', ['all']), ('strategies', ['S02', 'S06']), ('models', ['M00', 'M01', 'M05']), ('selection', ['F00']), ('representations', ['R01']), ('methods', ['H00']), ('learning', ['L00']), ('sampling', ['P00']), ('balance', ['B00']), ('overlap', ['independent'])]:
        p.add_argument('--' + key, nargs='+', default=default)
    p.add_argument('--profiles', nargs='+')
    p.add_argument('--profile')
    p.add_argument('--k', nargs='+', type=int, default=[10])
    p.add_argument('--vocabulary-sizes', nargs='+', type=int, default=[10000])
    p.add_argument('--hashing-dimensions', nargs='+', type=int, default=[16384])
    p.add_argument('--svd-components', nargs='+', type=int, default=[128])
    p.add_argument('--seeds', '--seed', nargs='+', type=int, default=[42])
    p.add_argument('--sampling-seeds', nargs='+', type=int, default=[42])
    p.add_argument('--ratios', nargs='+', default=['70-15-15'])
    p.add_argument('--outer-folds', nargs='+', type=int, default=[5])
    p.add_argument('--gap-days', type=int, default=7)
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--scoring', default='f1')
    p.add_argument('--timeout', type=int, default=3600)
    p.add_argument('--threshold', choices=['fixed', 'validation_f1', 'validation_fpr'], default='validation_f1')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--pretrained-batch', type=int, default=8)
    p.add_argument('--pretrained-length', type=int, default=128)
    p.add_argument('--prompt-batch', type=int, default=2)
    p.add_argument('--extended-checkpoints', type=Path)
    p.add_argument('--encoder-checkpoint', type=Path)
    p.add_argument('--llm-checkpoint', type=Path)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--max-runs', type=int, default=0)
    p.add_argument('--max-train', type=int, default=0)
    p.add_argument('--storage', choices=['metrics_only', 'research', 'full'], default='metrics_only')
    p.add_argument('--save-models', action='store_true')
    p.add_argument('--allow-subsampling', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT / 'results/benchmark')
    p.add_argument('--input-dir', type=Path, default=ROOT / 'data/interim', help='Canonical CSV directory; isolate pilot evidence from the original dataset')
    p.add_argument('--feature-cache-dir', type=Path, default=ROOT / 'data/processed/canonical_features')
    p.add_argument('--isolate-datasets', action='store_true', help='Load only the selected individual datasets for a non-external benchmark')
    p.add_argument('--feature-config', type=json.loads)
    p.add_argument('--representation-config', type=json.loads)
    p.add_argument('--optimization-config', type=json.loads)
    p.add_argument('--trust-legacy', action='store_true')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--explain', nargs='+', choices=['permutation', 'shap', 'lime'], default=['permutation'])
    p.add_argument('--measure-size', action='store_true')
    p.add_argument('--gpu-trees', action='store_true')
    p.add_argument('--gpu-lightgbm', action='store_true', help='Requires LightGBM compiled with OpenCL/CUDA GPU support')
    p.add_argument('--reserve-final', choices=['phreshphish'])
    p.add_argument('--min-free-gib', type=float, default=2)
    p.add_argument('--recover-dead', action='store_true')
    p.add_argument('--save-manifests', action='store_true')
    a = p.parse_args()
    if a.device == 'cuda' and (not a.dry_run):
        import torch
        if not torch.cuda.is_available():
            p.error('CUDA not available; use --device cpu or install CUDA PyTorch')
    if a.trust_legacy:
        p.error('Canonical IDs differ from historical IDs; audit historical results separately.')
    if a.save_models:
        a.storage = 'full'
    if a.profile and '--models' not in sys.argv:
        a.models = list(MODELS) if a.profile == 'all' else read('models.json')['profiles'][a.profile]
    if a.profiles:
        a.representations = ['all'] if a.profiles == ['all'] else [{'baseline': 'R01', 'char_tfidf': 'R07', 'hybrid': 'R17'}.get(x, x) for x in a.profiles]
    fc = read('feature_selection.json')['methods']
    rc = read('representations.json')['representations']
    hc = read('optimization.json')['methods']
    sc = read('experiments.json')['strategies']
    lc = load_learning_configurations(ROOT / 'configs/learning_curves.json')
    pc = load_sampling_policies(ROOT / 'configs/sampling.json')
    all_models = {**MODELS, **NLP_MODELS, **DEEP_MODELS, **PRETRAINED_MODELS, **EXTRA, **EXTENDED_MODELS}
    mids = pick(all_models, a.models)
    clean = pick(['raw', 'conflict_free', 'deduplicated'], ['raw' if x == 'baseline' else 'deduplicated' if x == 'strict' else x for x in a.cleaning])
    strategies = pick(sc, a.strategies)
    fids = pick(fc, a.selection)
    rids = pick(rc, a.representations)
    hids = pick(hc, a.methods)
    bids = pick(BALANCE, a.balance)
    lids = pick(lc, a.learning)
    pids = pick(pc, a.sampling)
    if a.feature_config:
        fids = [a.feature_config['id']]
        fc = {**fc, a.feature_config['id']: a.feature_config}
    if a.representation_config:
        rids = [a.representation_config['id']]
        rc = {**rc, a.representation_config['id']: a.representation_config}
    if a.optimization_config:
        hids = [a.optimization_config['id']]
        hc = {**hc, a.optimization_config['id']: a.optimization_config}
    paths = {x.stem: x for x in sorted(a.input_dir.resolve().glob('*.csv')) if not x.stem.endswith('_rejected') and (x.stem == 'synthetic' if a.dataset == ['synthetic'] else x.stem != 'synthetic')}
    if not paths:
        raise SystemExit('Run prepare_data.py first')
    names = pick(list(paths) + (['combined'] if len(paths) > 1 else []), a.dataset)
    if a.isolate_datasets:
        if 'combined' in names or set(strategies) & {'S17', 'S18'} or (a.reserve_final and a.reserve_final not in names):
            p.error('--isolate-datasets is only valid for individual non-external cohorts')
        paths = {n: paths[n] for n in names}
    datasets = {n: pd.read_csv(x, low_memory=False) for n, x in paths.items()}
    for df in datasets.values():
        df['collected_at'] = df['collection_date']
    if a.reserve_final:
        if a.reserve_final not in datasets:
            raise SystemExit('Reserved source missing')
        reserved = datasets[a.reserve_final].loc[lambda d: d.source_split.eq('test')]
        if reserved.empty:
            raise SystemExit('Reserved official test missing')
        domains = set(reserved.domain_group)
        urls = set(reserved.url_hash)
        datasets = {n: d.loc[~d.domain_group.isin(domains) & ~d.url_hash.isin(urls) & ~d.source_split.eq('test')].copy() for n, d in datasets.items()}
    numeric_cache = {}

    def inputs(frame, mid, rconf):
        if mid not in MODELS or (rconf['id'] != 'R01' and (not rconf.get('numeric'))):
            return frame.url.to_numpy()
        if not numeric_cache:
            cache_dir = a.feature_cache_dir.resolve()
            cache_dir.mkdir(parents=True, exist_ok=True)
            ids = []
            arrays = []
            lookup = {}
            offset = 0
            extractor_hash = hashlib.sha256(''.join((sha256_file(ROOT / f) for f in ['src/phishing/features.py', 'src/phishing/url_utils.py', 'src/phishing/psl.py', 'src/phishing/resources/phishing_hints.txt', 'src/phishing/resources/shorteners.txt'])).encode()).hexdigest()
            for name, data in datasets.items():
                identity = hashlib.sha256((sha256_file(paths[name]) + extractor_hash + BACKEND + str(a.reserve_final) + (sha256_file(paths[a.reserve_final]) if a.reserve_final else '')).encode()).hexdigest()
                path = cache_dir / f'{name}_{identity}.npy'
                if not path.is_file():
                    tmp = path.with_suffix('.part')
                    matrix = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(len(data), len(FEATURE_NAMES)))
                    for i, u in enumerate(data.url):
                        matrix[i] = list(extract_features(str(u)).values())
                    matrix.flush()
                    del matrix
                    tmp.replace(path)
                matrix = np.load(path, mmap_mode='r')
                if matrix.shape != (len(data), len(FEATURE_NAMES)):
                    raise ValueError('Feature cache shape mismatch')
                arrays.append(matrix)
                for i, sid in enumerate(data.sample_id.astype(str)):
                    lookup[sid] = (len(arrays) - 1, i)
            numeric_cache.update({'arrays': arrays, 'lookup': lookup})
        rows = np.empty((len(frame), len(FEATURE_NAMES)), dtype=np.float32)
        grouped = {}
        for i, sid in enumerate(frame.sample_id.astype(str)):
            source, j = numeric_cache['lookup'][sid]
            grouped.setdefault(source, ([], []))
            grouped[source][0].append(i)
            grouped[source][1].append(j)
        for source, (destination, indices) in grouped.items():
            rows[destination] = numeric_cache['arrays'][source][indices]
        result = pd.DataFrame(rows, columns=FEATURE_NAMES)
        if rconf['id'] != 'R01':
            result['url_raw'] = frame.url.to_numpy()
        return result
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    reg = ExperimentRegistry(out / 'experiments.sqlite')
    if a.recover_dead:
        print('[RECOVERED]', reg.recover_dead())
    attempted = 0
    planned = 0
    failed = 0
    skips = 0
    _, provenance = fingerprint(ROOT, {}, features=[str(x) for x in paths.values()], code=['scripts/benchmark_ml.py', 'src/phishing'], dependency_files=['pyproject.toml', *map(str, (ROOT / 'configs').glob('*.json')), *map(str, (ROOT / 'src/phishing/resources').glob('*.txt'))])
    provenance['psl_backend'] = BACKEND
    provenance['feature_dtype'] = 'float32'
    provenance['reserved_final_source'] = a.reserve_final
    import importlib.metadata as md
    for dep in ['torch', 'transformers', 'peft', 'optuna', 'cmaes', 'imbalanced-learn', 'tldextract', 'scipy', 'psutil', 'joblib']:
        try:
            provenance['runtime']['packages'][dep] = md.version(dep)
        except md.PackageNotFoundError:
            provenance['runtime']['packages'][dep] = None
    cohort_id = hashlib.sha256(json.dumps(provenance, sort_keys=True, default=str).encode()).hexdigest()
    atomic(out / 'current_cohort.json', {'cohort_fingerprint': cohort_id, 'reserved_final_source': a.reserve_final, 'data_kind': 'synthetic' if a.dataset == ['synthetic'] else 'real'})
    checkpoints = {}
    extended_paths = json.loads(a.extended_checkpoints.read_text()) if a.extended_checkpoints else {}
    ollama_tags = None

    def issue(cfg, error, kind='incompatible'):
        nonlocal skips, failed
        if kind == 'failed':
            failed += 1
        else:
            skips += 1
        jsonl(out / 'issues.jsonl', {**cfg, 'kind': kind, 'reason': str(error)})
        print('[SKIP]' if kind != 'failed' else '[ERROR]', str(error), flush=True)
    for name, policy, strategy, seed in itertools.product(names, clean, strategies, a.seeds):
        ratios_options = a.ratios if strategy in {'S01', 'S02', 'S03', 'S04', 'S05', 'S06', 'S11', 'S12', 'S13', 'S15'} else ['70-15-15']
        fold_options = a.outer_folds if strategy in {'S07', 'S08', 'S09', 'S10', 'S14'} else [5]
        overlap_options = a.overlap if strategy in {'S16', 'S17', 'S18'} else ['independent']
        for ratio, nfold, overlap in itertools.product(ratios_options, fold_options, overlap_options):
            cfg = dict(dataset=name, cleaning=policy, strategy=strategy, seed=seed, ratio=ratio, outer_folds=nfold, overlap_policy=overlap, gap_days=a.gap_days, catalog_version='canonical-v3')
            try:
                generated = False
                for target, fold, manifest in outer_protocol(datasets, name, strategy, policy, seed, tuple((int(v) / 100 for v in ratio.split('-'))), nfold, a.gap_days, overlap):
                    generated = True
                    base = {**cfg, 'target': target, 'outer_fold': fold, 'reserve_final': a.reserve_final, 'diagnostics': a.diagnostics, 'explain': a.explain if a.diagnostics else [], 'measure_size': a.measure_size}
                    if isinstance(manifest, Exception):
                        issue(base, manifest)
                        continue
                    parts = [manifest[manifest.split.eq(s)].drop(columns='split').reset_index(drop=True) for s in ['train', 'validation', 'test']]
                    train, val, test = parts
                    diag = describe_manifest(manifest)
                    split_hash = hashlib.sha256(''.join((partition_fingerprint(x) for x in parts)).encode()).hexdigest()
                    base['split_fingerprint'] = split_hash
                    splitdir = out / 'splits' / split_hash
                    splitdir.mkdir(parents=True, exist_ok=True)
                    if not (splitdir / 'summary.json').exists():
                        atomic(splitdir / 'summary.json', {**base, **diag})
                    jsonl(out / 'split_protocols.jsonl', {**base, **diag})
                    if (a.save_manifests or a.storage != 'metrics_only') and (not (splitdir / 'manifest.csv.gz').exists()):
                        manifest[['sample_id', 'label', 'source', 'split', 'domain_group', 'url_hash']].to_csv(splitdir / 'manifest.csv.gz', index=False, compression='gzip')
                    for l, pid, ss in itertools.product(lids, pids, a.sampling_seeds):
                        exp = LearningExperiment(lc[l], pc[pid], ss)
                        try:
                            partitions = prepare_learning_partitions(train, val, test, exp)
                        except ValueError as exc:
                            issue({**base, 'learning_id': l, 'sampling_id': pid}, exc)
                            continue
                        sample = partitions.train.reset_index(drop=True)
                        for mid, rid, fid, hid, bid in itertools.product(mids, rids, fids, hids, bids):
                            if hid in {'H04', 'H05', 'H10'} and mid not in RESOURCE_PARAMETERS:
                                continue
                            if hid == 'H08' and len(CONTINUOUS_SPACES.get(mid, {})) < 2:
                                continue
                            if bid in {'B01', 'B02', 'B17'} and hid != 'H00':
                                continue
                            if mid not in MODELS and (rid != 'R01' or fid != 'F00' or hid != 'H00' or (bid not in {'B00', 'B18', 'B19'})):
                                continue
                            if rid != 'R01' and fid != 'F00' or (fid in {'F19', 'F20'} and hid != 'H00') or (bid in {'B14', 'B15', 'B16'} and (mid != 'M05' or hid != 'H00')) or (bid not in {'B00', 'B18', 'B19'} and rid != 'R01'):
                                continue
                            fcfg = fc[fid]
                            rbase = rc[rid]
                            hcfg = {**hc[hid], 'trials': a.trials, 'cv_folds': a.folds, 'scoring': a.scoring, 'timeout_seconds': a.timeout}
                            hcfg.update(a.optimization_config or {})
                            branches = rbase.get('branches', [])
                            voc = a.vocabulary_sizes if any((b['type'] != 'hashing' for b in branches)) else [None]
                            hashes = a.hashing_dimensions if any((b['type'] == 'hashing' for b in branches)) else [None]
                            svds = a.svd_components if any((b.get('svd') for b in branches)) else [None]
                            for k, vocab, hd, svd in itertools.product(a.k if fcfg.get('uses_k') else [None], voc, hashes, svds):
                                fconf = {**fcfg, 'id': fid}
                                rconf = {**rbase, 'id': rid, 'min_df': 2, 'lowercase': False}
                                if k is not None:
                                    fconf['k'] = k
                                if vocab is not None:
                                    rconf['max_features'] = vocab
                                if hd is not None:
                                    rconf['hashing_features'] = hd
                                if svd is not None:
                                    rconf['svd_components'] = svd
                                rconf.update(a.representation_config or {})
                                fconf.update(a.feature_config or {})
                                config = {**base, 'learning_id': l, 'sampling_id': pid, 'sampling_seed': ss, 'model': mid, 'profile': rid, 'selection': fid, 'optimization_id': hid, 'balance_id': bid, 'feature_config': fconf, 'representation_config': rconf, 'optimization_config': hcfg, 'jobs': a.jobs, 'device': ('cuda' if ((a.gpu_trees and mid in {'M13', 'M15'}) or (a.gpu_lightgbm and mid == 'M14')) else a.device if mid in DEEP_MODELS or mid in PRETRAINED_MODELS or mid in {'Q01', 'Q02', 'Q03'} else 'cpu'), 'epochs': a.epochs, 'storage': a.storage, 'threshold_policy': 'validation_fpr' if bid == 'B18' else a.threshold, 'scoring': a.scoring, 'trials': a.trials, 'folds': a.folds, 'max_train': a.max_train}
                                planned += 1
                                if a.dry_run:
                                    if planned <= 10:
                                        print('[PLAN]', config)
                                    continue
                                if a.max_runs and attempted >= a.max_runs:
                                    print('[LIMIT]', attempted)
                                    return 1 if failed else 0
                                effective = sample
                                try:
                                    if mid in MODELS:
                                        limit = MODELS[mid].get('max_train_samples', 0)
                                        if a.max_train:
                                            limit = min(limit or a.max_train, a.max_train)
                                        if limit and len(effective) > limit:
                                            if not a.allow_subsampling:
                                                raise ValueError('Training cap requires --allow-subsampling')
                                            from sklearn.model_selection import train_test_split
                                            effective, _ = train_test_split(effective, train_size=limit, stratify=effective.label, random_state=seed)
                                    elif a.max_train and len(effective) > a.max_train:
                                        if not a.allow_subsampling:
                                            raise ValueError('Training cap requires --allow-subsampling')
                                        from sklearn.model_selection import train_test_split
                                        effective, _ = train_test_split(effective, train_size=a.max_train, stratify=effective.label, random_state=seed)
                                    effective = effective.reset_index(drop=True)
                                    config['actual_train_size'] = len(effective)
                                    config['actual_train_hash'] = hashlib.sha256('\n'.join(effective.sample_id.astype(str)).encode()).hexdigest()
                                    inner = build_internal_cv(effective.url, effective.label, effective, strategy, a.folds, seed, a.gap_days) if hid != 'H00' or fid in {'F19', 'F20'} else None
                                    if mid in MODELS:
                                        mconfig = {**MODELS[mid], 'params': dict(MODELS[mid]['params']), 'representation': rconf, 'feature_selection': fconf, 'balance': bid}
                                        if config['device'] == 'cuda' and mid == 'M13':
                                            mconfig['params']['device'] = 'cuda'
                                        if config['device'] == 'cuda' and mid == 'M15':
                                            mconfig['params']['task_type'] = 'GPU'
                                        if config['device'] == 'cuda' and mid == 'M14':
                                            mconfig['params']['device_type'] = 'gpu'
                                        estimator = build_model(mid, mconfig, seed, a.jobs, inner_cv=inner)
                                    elif mid in NLP_MODELS:
                                        estimator = make_nlp_pipeline(mid, seed)
                                    elif mid in DEEP_MODELS:
                                        estimator = CharacterClassifier(DEEP_MODELS[mid][1], seed, epochs=a.epochs, device=a.device)
                                    elif mid == 'Q00':
                                        estimator = RetrievalClassifier()
                                    elif mid in HF_MODELS:
                                        cp = Path(extended_paths[mid]).resolve() if mid in extended_paths else None
                                        if cp is None or not cp.is_dir():
                                            raise ValueError(f'Missing checkpoint for {mid}; run download_extended.py')
                                        if cp not in checkpoints:
                                            checkpoints[cp] = {str(f.relative_to(cp)): sha256_file(f) for f in sorted(cp.rglob('*')) if f.is_file()}
                                        config.update(checkpoint=str(cp), checkpoint_hashes=checkpoints[cp], pretrained_batch=a.pretrained_batch, pretrained_length=a.pretrained_length)
                                        config['device'] = a.device
                                        estimator = ExtendedHFClassifier(str(cp), HF_MODELS[mid][1], a.device, seed, a.epochs, a.pretrained_batch, a.pretrained_length)
                                    elif mid in OLLAMA_MODELS:
                                        if ollama_tags is None:
                                            ollama_tags = {m['name']:m for m in ollama_request('/api/tags')['models']}
                                        tag, mode = OLLAMA_MODELS[mid]
                                        if tag not in ollama_tags:
                                            raise ValueError(f'Missing Ollama model {tag}')
                                        config.update(checkpoint=tag, checkpoint_digest=ollama_tags[tag]['digest'], ollama_version=ollama_request('/api/version')['version'], prompt_batch=a.prompt_batch, device='ollama_auto')
                                        config['threshold_policy'] = 'fixed'
                                        if bid == 'B18':
                                            continue
                                        estimator = OllamaClassifier(tag, mode, seed, batch_size=a.prompt_batch)
                                    else:
                                        cp = a.encoder_checkpoint if mid in {'T00', 'T01'} else a.llm_checkpoint
                                        if cp is None or not cp.is_dir():
                                            raise ValueError('Local model checkpoint required')
                                        cp = cp.resolve()
                                        if cp not in checkpoints:
                                            checkpoints[cp] = {str(f.relative_to(cp)): sha256_file(f) for f in sorted(cp.rglob('*')) if f.is_file()}
                                        config['checkpoint'] = str(cp)
                                        config['checkpoint_hashes'] = checkpoints[cp]
                                        config.update(pretrained_batch=a.pretrained_batch, pretrained_length=a.pretrained_length, prompt_batch=a.prompt_batch)
                                        estimator = make_pretrained_pipeline(mid, str(cp), seed, a.device, epochs=a.epochs, batch_size=a.pretrained_batch, max_length=a.pretrained_length) if mid in PRETRAINED_MODELS else PromptClassifier(str(cp), {'Q01': 'zero', 'Q02': 'few', 'Q03': 'rag'}[mid], a.device, seed, batch_size=a.prompt_batch)
                                except (ValueError, ImportError, OSError, RuntimeError) as exc:
                                    issue(config, exc, 'failed' if mid in EXTENDED_MODELS else 'incompatible')
                                    continue
                                from phishing.ml.learning.integration import LearningPartitions
                                actual_partitions = LearningPartitions(effective, val, test, partitions.metadata)
                                config.update(build_learning_fingerprints(config, exp, actual_partitions))
                                config['cohort_fingerprint'] = cohort_id
                                payload = {**provenance, 'params': config}
                                digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
                                folder = out / 'runs' / digest
                                invalid = False
                                if (folder / 'metrics.json').exists():
                                    try:
                                        old = json.loads((folder / 'metrics.json').read_text())
                                        invalid = old.get('fingerprint') != digest or 'f1' not in old or (a.storage in {'research', 'full'} and (not (folder / 'predictions.csv').is_file())) or (a.storage == 'full' and (not (folder / 'model.joblib').is_file()))
                                    except (OSError, ValueError):
                                        invalid = True
                                if shutil.disk_usage(out).free / 1024 ** 3 < a.min_free_gib:
                                    raise SystemExit('Minimum free disk limit reached')
                                claim = reg.claim(digest, config, payload, force=a.force or invalid)
                                if claim != 'execute':
                                    print('[REGISTRY]', claim, digest[:12])
                                    continue
                                attempted += 1
                                folder.mkdir(parents=True, exist_ok=True)
                                try:
                                    started_features = time.perf_counter()
                                    X = inputs(effective, mid, rconf)
                                    V = inputs(val, mid, rconf)
                                    T = inputs(test, mid, rconf)
                                    feature_seconds = time.perf_counter() - started_features
                                    y = effective.label.to_numpy()
                                    gpu = config['device'] == 'cuda'
                                    if gpu and mid not in MODELS:
                                        import torch
                                        torch.cuda.reset_peak_memory_stats()
                                    with ResourceMonitor() as monitor:
                                        estimator, op = optimize_model(estimator, mid, X, y, inner, hcfg, seed)
                                        t = time.perf_counter()
                                        estimator.fit(X, y)
                                        train_time = time.perf_counter() - t
                                        vs, kind = scores(estimator, V)
                                        thr = choose_threshold(val.label.to_numpy(), vs, kind, 'fixed' if config['threshold_policy'] == 'fixed' else 'validation_f1')
                                        if config['threshold_policy'] == 'validation_fpr':
                                            thr = select_threshold(val.label.to_numpy(), vs)['threshold']
                                            thr = float(np.nextafter(max(vs), np.inf)) if not np.isfinite(thr) else thr
                                        t = time.perf_counter()
                                        ts, _ = scores(estimator, T)
                                        infer = time.perf_counter() - t
                                        metrics = evaluate(test.label.to_numpy(), ts, thr)
                                        vm = evaluate(val.label.to_numpy(), vs, thr)
                                    record = {**config, **partitions.metadata, **diag, **metrics, 'fingerprint': digest, 'origin': 'current', 'data_kind': 'synthetic' if name == 'synthetic' else 'real', 'training_time_s': train_time, 'inference_time_s': infer, 'optimization_time_s': op['optimization_seconds'], 'evaluated_candidates': op['candidate_count'], 'best_params': op['best_params'], 'validation_f1': vm['f1'], 'validation_roc_auc': vm['roc_auc'], 'score_kind': kind, 'inference_ms_per_url': 1000 * infer / len(test), 'model_name': MODELS[mid]['name'] if mid in MODELS else all_models[mid][0] if isinstance(all_models[mid], tuple) else all_models[mid], 'status': 'completed', 'resources': monitor.summary(), 'tpr_at_fpr_1pct': tpr_at_fpr(test.label.to_numpy(), ts) if kind != 'hard_label' else None, 'subsampled': len(effective) != len(sample), 'platform': platform.platform()}
                                    if gpu and mid not in MODELS:
                                        record['gpu_peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 1024 ** 2
                                    record['feature_prepare_seconds'] = feature_seconds
                                    record['peak_ram_mb'] = record['resources']['peak_rss_mb']
                                    record['average_ram_mb'] = record['resources']['average_rss_mb']
                                    record['throughput_urls_s'] = len(test) / max(infer, 1e-12)
                                    record['total_fit_seconds'] = train_time + op['optimization_seconds']
                                    record['fixed_threshold_metrics'] = {k: v for k, v in evaluate(test.label.to_numpy(), ts, 0.5 if kind in {'probability','hard_label'} else 0.0).items() if k not in {'roc', 'pr'}}
                                    fixed_fpr = select_threshold(val.label.to_numpy(), vs)['threshold']
                                    fixed_fpr = float(np.nextafter(max(vs), np.inf)) if not np.isfinite(fixed_fpr) else fixed_fpr
                                    record['validation_fpr1_threshold_metrics'] = {k: v for k, v in evaluate(test.label.to_numpy(), ts, fixed_fpr).items() if k not in {'roc', 'pr'}}
                                    if kind == 'hard_label':
                                        for metric in ('roc_auc','average_precision','roc','pr','validation_roc_auc','validation_fpr1_threshold_metrics'):
                                            record[metric] = None
                                        for metric in ('roc_auc','average_precision'):
                                            record['fixed_threshold_metrics'][metric] = None
                                    record['validation_fpr'] = vm['fpr']
                                    record['validation_recall'] = vm['recall']
                                    record['sampling_effective_train_size'] = len(sample)
                                    record['effective_train_size'] = len(effective)
                                    record['effective_fraction'] = len(effective) / len(train)
                                    record['actual_train_size'] = len(effective)
                                    record['actual_train_phishing_ratio'] = float(effective.label.mean())
                                    if a.diagnostics:
                                        from phishing.ml.diagnostics import robustness, explain_numeric
                                        try:
                                            record['robustness'] = robustness(estimator, val.url.to_numpy(), val.label, thr, seed=seed)
                                            t0 = time.perf_counter()
                                            scores(estimator, val.url.to_numpy()[:1])
                                            record['end_to_end_single_url_ms'] = 1000 * (time.perf_counter() - t0)
                                        except Exception as exc:
                                            record['robustness_error'] = str(exc)
                                        if mid in MODELS and rid == 'R01':
                                            try:
                                                record['explanations'] = explain_numeric(estimator, X, V, val.label, thr, seed, tuple(a.explain))
                                                if not (splitdir / 'feature_shift.csv').exists():
                                                    from phishing.splitting.diagnostics import feature_distribution_shift
                                                    feature_distribution_shift(X, T, FEATURE_NAMES).to_csv(splitdir / 'feature_shift.csv', index=False)
                                            except Exception as exc:
                                                record['explanation_error'] = str(exc)
                                    if hasattr(estimator, 'loss_history_'):
                                        record['loss_history'] = estimator.loss_history_
                                    if mid in MODELS:
                                        try:
                                            transformed = estimator.named_steps['input'].transform(X[:1])
                                            transformed = estimator.named_steps['representation'].transform(transformed) if estimator.named_steps['representation'] != 'passthrough' else transformed
                                            sel = estimator.named_steps['selection']
                                            record['output_features'] = int((sel.transform(transformed) if sel != 'passthrough' else transformed).shape[1])
                                            if rid == 'R01':
                                                from phishing.ml.feature_selection import describe_fitted_selector
                                                record['feature_selection_report'] = describe_fitted_selector(estimator, transformed)
                                        except Exception as exc:
                                            record['diagnostic_error'] = str(exc)
                                    if bid == 'B19':
                                        recall = metrics['recall']
                                        fpr = metrics['fpr']
                                        record['prevalence_scenarios'] = [{'prevalence': p, 'expected_precision': p * recall / (p * recall + (1 - p) * fpr) if p * recall + (1 - p) * fpr else 0, 'expected_false_positives_per_million': (1 - p) * fpr * 1000000.0} for p in [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]]
                                    if a.storage in {'research', 'full'}:
                                        pd.DataFrame({'sample_id': test.sample_id, 'label': test.label, 'score': ts, 'prediction': (ts >= thr).astype(int)}).to_csv(folder / 'predictions.csv', index=False)
                                    if a.storage == 'full' or a.measure_size:
                                        tmp = folder / 'model.joblib.part'
                                        try:
                                            joblib.dump({'estimator': estimator, 'threshold': thr, 'score_kind': kind, 'config': config}, tmp, compress=3)
                                            record['model_size_bytes'] = tmp.stat().st_size
                                            if a.storage == 'full':
                                                tmp.replace(folder / 'model.joblib')
                                        finally:
                                            tmp.unlink(missing_ok=True)
                                    atomic(folder / 'search_history.json', op.get('history', []))
                                    atomic(folder / 'metrics.json', record)
                                    reg.finish(digest, folder / 'metrics.json')
                                    print('[COMPLETED]', mid, name, strategy, policy, round(metrics['f1'], 4), flush=True)
                                except KeyboardInterrupt:
                                    reg.stop(digest, 'interrupted', 'KeyboardInterrupt')
                                    raise
                                except Exception as exc:
                                    reg.stop(digest, 'failed', repr(exc))
                                    issue(config, exc, 'failed')
                if not generated:
                    issue(cfg, 'Protocol not applicable to this cohort')
            except ValueError as exc:
                issue(cfg, exc)
    print('[SUMMARY]', reg.summary(), 'planned', planned, 'attempted', attempted, 'incompatible', skips, 'failed', failed)
    return int(failed > 0)
if __name__ == '__main__':
    sys.exit(main())
