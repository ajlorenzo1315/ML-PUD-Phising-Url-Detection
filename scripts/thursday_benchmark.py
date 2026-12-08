"""Deadline-oriented, auditable successive benchmark. Run offline on URL strings.

Pilot datasets are separate immutable CSVs; all metrics remain actual results.
Select pipelines using validation on identical partitions, never test F1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import fcntl
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/thursday.json").read_text())
STRATEGIES = json.loads((ROOT / "configs/experiments.json").read_text())["strategies"]
SOURCES = list(json.loads((ROOT / "configs/datasets.json").read_text()))
CLASSICAL = list(json.loads((ROOT / "configs/models.json").read_text())["models"])
DEPLOYABLE = set(CLASSICAL) | {f"N{i:02d}" for i in range(7)} | {"Q00"}
REFS = [f"S{i:02d}" for i in range(1, 7)] + ["S13", "S15"]
BASE = {"profile": "R01", "selection": "F00", "optimization_id": "H00", "balance_id": "B00"}
AXIS_FIELDS = {"representations": "profile", "selection": "selection", "methods": "optimization_id", "balance": "balance_id", "learning": "learning_id", "sampling": "sampling_id"}
PARTITION_FIELDS = ["actual_train_hash", "validation_partition_fingerprint", "test_partition_fingerprint"]
SAFE_URLS = ["https://www.example.org/", "https://docs.example.com/help", "http://secure-account-verify.example.invalid/login?redirect=account", "http://192.0.2.10/verify-account?session=123"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str, allow_nan=False) + "\n")
    tmp.replace(path)


def append_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")


def quota(counts: dict, cap: int) -> dict:
    """Proportional quotas with at least two rows per nonempty stratum when possible."""
    cap = min(cap, sum(counts.values()))
    if cap < sum(min(2, n) for n in counts.values()):
        raise ValueError("Pilot cap too small for the existing label/source_split strata")
    if cap == sum(counts.values()):
        return dict(counts)
    ideals = {k: cap * n / sum(counts.values()) for k, n in counts.items()}
    q = {k: min(n, max(min(2, n), int(ideals[k]))) for k, n in counts.items()}
    while sum(q.values()) > cap:
        eligible = [k for k in q if q[k] > min(2, counts[k])]
        k = max(eligible, key=lambda x: (q[x] - ideals[x], str(x)))
        q[k] -= 1
    while sum(q.values()) < cap:
        eligible = [k for k in q if q[k] < counts[k]]
        k = max(eligible, key=lambda x: (ideals[x] - q[x], str(x)))
        q[k] += 1
    return q


def sample_csv(source: Path, destination: Path, cap: int, seed: int = 42) -> dict:
    """Chunked priority sampling stratified by label and original split.

    URLs and original dates are kept verbatim. Source order is restored; neither
    feature extraction nor normalization is fitted using a validation/test fold.
    """
    counts = Counter()
    reservoirs = {}
    offset = 0
    required = {"sample_id", "url", "label", "source", "source_split", "domain_group", "url_hash", "collection_date", "hostname"}
    for chunk in pd.read_csv(source, chunksize=50000, low_memory=False, dtype={"sample_id": str, "source_split": str}):
        if not required <= set(chunk):
            raise ValueError(f"{source}: missing canonical columns {required - set(chunk)}")
        if not chunk.label.isin([0, 1]).all() or chunk.sample_id.isna().any():
            raise ValueError(f"{source}: invalid labels or sample IDs")
        chunk["_pilot_order"] = np.arange(offset, offset + len(chunk))
        offset += len(chunk)
        keys = chunk.sample_id.astype(str) + "|" + str(seed)
        chunk["_pilot_priority"] = pd.util.hash_pandas_object(keys, index=False).to_numpy(dtype=np.uint64)
        chunk["_pilot_stratum"] = chunk.label.astype(str) + "|" + chunk.source_split.fillna("<missing>")
        for name, group in chunk.groupby("_pilot_stratum", sort=True):
            counts[name] += len(group)
            small = group.nsmallest(cap, "_pilot_priority")
            if name in reservoirs:
                small = pd.concat([reservoirs[name], small], ignore_index=True).nsmallest(cap, "_pilot_priority")
            reservoirs[name] = small.copy()
    if not offset:
        raise ValueError(f"Empty dataset: {source}")
    q = quota(dict(counts), cap)
    df = pd.concat([reservoirs[k].nsmallest(q[k], "_pilot_priority") for k in sorted(q)], ignore_index=True)
    df = df.sort_values("_pilot_order").drop(columns=["_pilot_order", "_pilot_priority", "_pilot_stratum"])
    if df.label.nunique() != 2 or not df.sample_id.is_unique:
        raise ValueError(f"Pilot for {source.stem} has invalid classes or duplicate IDs")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".part")
    df.to_csv(tmp, index=False)
    tmp.replace(destination)
    return {"original_rows": offset, "pilot_rows": len(df), "original_strata": dict(counts), "pilot_strata": q, "pilot_sha256": digest(destination)}


def prepare_pilot(input_dir: Path, out: Path, sources: list[str], cap: int, seed: int) -> Path:
    folder = out / "data"
    manifest_path = out / "sampling_manifest.json"
    source_hashes = {n: digest(input_dir / f"{n}.csv") for n in sources}
    identity = {"version": 1, "source_hashes": source_hashes, "cap_per_source": cap, "seed": seed, "sources": sources, "sampler": "label_source_split_hash_priority"}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("identity") != identity:
            raise ValueError(f"Pilot inputs/options changed: {out}. Use a new --output, do not mix cohorts.")
        for n in sources:
            if not (folder / f"{n}.csv").is_file() or digest(folder / f"{n}.csv") != old["datasets"][n]["pilot_sha256"]:
                raise ValueError(f"Pilot CSV changed: {n}. Use a new output.")
        return folder
    info = {}
    for n in sources:
        info[n] = sample_csv(input_dir / f"{n}.csv", folder / f"{n}.csv", cap, seed)
        print(f"[PILOT] {n}: {info[n]['pilot_rows']}/{info[n]['original_rows']} rows", flush=True)
    write_json(manifest_path, {"identity": identity, "datasets": info, "note": "Subsample of real data; not a full-dataset evaluation. Official test is sampled for protocol S16, not reserved for independent confirmation."})
    return folder


def completed_runs(root: Path) -> list[dict]:
    db = root / "experiments.sqlite"
    cohort = root / "current_cohort.json"
    if not db.is_file() or not cohort.is_file():
        return []
    cid = json.loads(cohort.read_text())["cohort_fingerprint"]
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10) as con:
        fps = con.execute("SELECT fingerprint FROM experiments WHERE status='completed'").fetchall()
    rows = []
    for (fp,) in fps:
        p = root / "runs" / fp / "metrics.json"
        if not p.is_file():
            continue
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if r.get("fingerprint") == fp and r.get("cohort_fingerprint") == cid and r.get("data_kind") == "real":
            rows.append(r)
    return rows


def rank_key(r: dict):
    return (-float(r["validation_f1"]), str(r["model"]), str(r["fingerprint"]))


def eligible(rows: list[dict], dataset: str, strategy: str, seed: int, model: str | None = None, baseline: bool = False, deployable: bool = False) -> list[dict]:
    """Candidates for exactly one holdout; no use of test scores for selection."""
    selected = []
    for r in rows:
        v = r.get("validation_f1")
        if (r.get("dataset") != dataset or r.get("strategy") != strategy or r.get("cleaning") != "deduplicated" or r.get("seed") != seed or r.get("outer_fold") != 0 or r.get("ratio") != "70-15-15" or r.get("target") is not None or r.get("learning_id") != "L00" or r.get("sampling_id") != "P00" or r.get("threshold_policy") != "validation_f1" or r.get("model") not in (DEPLOYABLE if deployable else CLASSICAL) or r.get("model") == "M00" or r.get("balance_id") in {"B18", "B19"} or r.get("subsampled") or v is None or not math.isfinite(float(v)) or not all(r.get(k) for k in PARTITION_FIELDS)):
            continue
        if model and r["model"] != model:
            continue
        if baseline and any(r.get(k) != val for k, val in BASE.items()):
            continue
        selected.append(r)
    return selected


def matched(rows: list[dict], anchor: dict) -> list[dict]:
    fields = PARTITION_FIELDS + ["cohort_fingerprint", "epochs", "jobs", "trials", "folds", "scoring", "sampling_seed"]
    return [r for r in rows if all(r.get(k) == anchor.get(k) for k in fields)]


def best_candidate(rows: list[dict], focus: str, reference: str, seed: int, model: str | None = None, baseline: bool = False, deployable: bool = False) -> dict | None:
    candidates = eligible(rows, focus, reference, seed, model, baseline, deployable)
    anchors = [r for r in eligible(rows, focus, reference, seed, baseline=True) if r["model"] == "M01"]
    if not candidates or not anchors:
        return None
    # M01 anchors the same training membership, order, validation, and test.
    anchor = sorted(anchors, key=lambda r: r["fingerprint"])[0]
    candidates = matched(candidates, anchor)
    return min(candidates, key=rank_key) if candidates else None


def choose_demo(rows, focus, reference, seed, *, baseline_only=False):
    classical = best_candidate(rows, focus, reference, seed, baseline=True)
    if classical is None:
        return None
    candidates = matched(eligible(rows, focus, reference, seed, baseline=True, deployable=True), classical)
    if not baseline_only:
        tuned = best_candidate(rows, focus, reference, seed, model=classical["model"])
        if tuned:
            candidates.append(tuned)
    return min(candidates, key=rank_key) if candidates else classical


def pipeline(r: dict) -> dict:
    return {k: r[k] for k in ["model", "profile", "selection", "optimization_id", "balance_id", "fingerprint", "validation_f1", "dataset", "strategy", "seed", *PARTITION_FIELDS]}


def terminate_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    for sig, wait in [(signal.SIGINT, 6), (signal.SIGTERM, 3), (signal.SIGKILL, 2)]:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            break
        except subprocess.TimeoutExpired:
            continue
    # Descendant workers may survive the parent after SIGINT.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class Runner:
    def __init__(self, a):
        self.a = a
        self.out = a.output
        self.out.mkdir(parents=True, exist_ok=True)
        self.deadline = time.monotonic() + a.hours * 3600
        self.env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        self.env.update({"OLLAMA_HOST": "127.0.0.1:11434", "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NUM_PARALLEL": "1"})
        self.ollama = None
        self.ollama_log = None

    def task(self, name, args, seconds, extra=None):
        seconds = min(seconds, max(0, self.deadline - time.monotonic()))
        meta = {"task": name, "command": [str(x) for x in args], "limit_seconds": round(seconds, 2), "started_at": datetime.now(timezone.utc).isoformat(), **(extra or {})}
        if self.a.plan:
            print("[PLAN]", name, " ".join(map(str, args)), flush=True)
            append_json(self.out / "planned_tasks.jsonl", meta)
            return False
        if seconds < 1:
            append_json(self.out / "task_log.jsonl", {**meta, "status": "not_run_budget"})
            return False
        logs = self.out / "logs"
        logs.mkdir(exist_ok=True)
        log = logs / f"{name}_{time.time_ns()}.log"
        started = time.monotonic()
        print(f"[START] {name} | budget={seconds:.0f}s | log={log}", flush=True)
        with log.open("w", encoding="utf-8") as f:
            proc = subprocess.Popen([str(x) for x in args], cwd=ROOT, env=self.env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=seconds)
                status = "finished" if rc == 0 else "nonzero_exit"
            except subprocess.TimeoutExpired:
                terminate_group(proc)
                rc, status = proc.returncode, "timeout"
            except KeyboardInterrupt:
                terminate_group(proc)
                append_json(self.out / "task_log.jsonl", {**meta, "status": "interrupted", "log": str(log), "elapsed_s": time.monotonic() - started})
                raise
        append_json(self.out / "task_log.jsonl", {**meta, "status": status, "returncode": rc, "log": str(log), "elapsed_s": round(time.monotonic() - started, 3)})
        print(f"[END] {name}: {status}; {time.monotonic() - started:.1f}s", flush=True)
        return status == "finished"

    def benchmark(self, name, data, result, datasets, strategies, models, seconds, *, seed=None, full=False, isolate=False, options=None, device=None):
        a = self.a
        device = device or a.device
        seed = a.seed if seed is None else seed
        args = [sys.executable, "-u", "scripts/benchmark_ml.py", "--input-dir", data, "--feature-cache-dir", self.out / "feature_cache", "--output", result, "--dataset", *datasets, "--strategies", *strategies, "--models", *models, "--cleaning", "deduplicated", "--seeds", str(seed), "--sampling-seeds", str(seed), "--outer-folds", "3", "--ratios", "70-15-15", "--jobs", str(a.jobs), "--device", device, "--epochs", str(a.epochs), "--pretrained-batch", str(a.batch), "--pretrained-length", "128", "--prompt-batch", "1", "--folds", "3", "--trials", str(a.trials), "--timeout", str(max(10, int(seconds * .6))), "--max-train", "0", "--storage", "full" if full else "research", "--vocabulary-sizes", "5000", "--svd-components", "64", "--hashing-dimensions", "4096", "--k", "10", "--recover-dead"]
        # Same optimizer timeout must be used in baseline and later phases for
        # registry reuse and controlled comparisons. Override the dynamic value.
        args[args.index("--timeout") + 1] = str(a.search_seconds)
        if device == "cuda":
            args += ["--gpu-trees"]
        if isolate:
            args += ["--isolate-datasets"]
        args += options or []
        return self.task(name, args, seconds, {"scope": str(result.name), "datasets": datasets, "strategies": strategies, "models": models})

    def start_ollama(self):
        import shutil
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def ready():
            try:
                with opener.open("http://127.0.0.1:11434/api/version", timeout=2) as r:
                    return r.status == 200
            except OSError:
                return False
        if ready():
            return True
        if not shutil.which("ollama"):
            return False
        self.ollama_log = (self.out / "ollama_server.log").open("a")
        self.ollama = subprocess.Popen(["ollama", "serve"], env=self.env, stdout=self.ollama_log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(15):
            if ready():
                return True
            if self.ollama.poll() is not None:
                break
            time.sleep(1)
        return False

    def close(self):
        if self.ollama:
            terminate_group(self.ollama)
        if self.ollama_log:
            self.ollama_log.close()


def base_options(r: dict) -> list[str]:
    return ["--representations", r["profile"], "--selection", r["selection"], "--methods", r["optimization_id"], "--balance", r["balance_id"]]


def replace_option(options: list[str], key: str, values: list[str]) -> list[str]:
    # Options are explicit pairs with one value in base_options.
    out = list(options)
    flag = "--" + key
    if flag in out:
        i = out.index(flag)
        out[i+1:i+2] = values
    else:
        out += [flag, *values]
    return out


def run_strategies(r, pilot, names, focus):
    a = r.a
    ids = list(STRATEGIES) if a.strategies == ["all"] else a.strategies
    ids = list(dict.fromkeys(([a.reference] if a.reference in ids else []) + ids))
    ordered = [focus] + [n for n in names if n != focus]
    all_names = ordered + (["combined"] if len(names) > 1 else [])
    for sid in ids:
        if sid == "S16":
            use = ["phreshphish"] if "phreshphish" in names else []
        elif sid == "S17":
            use = ordered if len(names) > 1 else []
        elif sid == "S18":
            use = ["combined"] if len(names) > 1 else []
        else:
            use = all_names
        if not use:
            append_json(r.out / "task_log.jsonl", {"task": f"strategy_{sid}", "status": "not_applicable", "reason": "Required external/official source missing"})
            continue
        r.benchmark(f"strategy_{sid}", pilot, r.out / "pilot", use, [sid], a.strategy_models, a.strategy_seconds)


def run_models(r, pilot, names, focus):
    a = r.a
    # A baseline anchor is mandatory; the expensive models are last.
    model_order = list(dict.fromkeys(["M01"] + a.models))
    for mid in model_order:
        r.benchmark(f"model_{mid}", pilot, r.out / "pilot", [focus], [a.reference], [mid], a.task_seconds)
    if a.plan:
        print("[PLAN] select top classical candidates on matching validation partition; cross-source screening follows")
        return
    rows = completed_runs(r.out / "pilot")
    winner = best_candidate(rows, focus, a.reference, a.seed, baseline=True)
    if not winner:
        return
    ranked = sorted(matched(eligible(rows, focus, a.reference, a.seed, baseline=True), winner), key=rank_key)
    top = list(dict.fromkeys(x["model"] for x in ranked))[:a.top]
    deployable_ranked = sorted(matched(eligible(rows, focus, a.reference, a.seed, baseline=True, deployable=True), winner), key=rank_key)
    best_text = next((x["model"] for x in deployable_ranked if x["model"].startswith("N") or x["model"] == "Q00"), None)
    if best_text and best_text not in top:
        top.append(best_text)
    write_json(r.out / "model_selection.json", {"rule": "Validation F1 only; exact matching against M01; classical deployable subset", "winner": pipeline(winner), "top": [pipeline(x) for x in deployable_ranked if x["model"] in top]})
    others = [n for n in names if n != focus] + (["combined"] if len(names) > 1 else [])
    for mid in top:
        if others:
            r.benchmark(f"cross_source_{mid}", pilot, r.out / "pilot", others, [a.reference], [mid], a.cross_seconds)


def save_pilot_demo(r, pilot, focus, candidate):
    a = r.a
    return r.benchmark("pilot_demo_" + candidate["model"], pilot, r.out / "pilot_demo", [focus], [a.reference], [candidate["model"]], a.final_seconds, full=True, options=base_options(candidate))


def run_techniques(r, pilot, focus):
    a = r.a
    if a.plan:
        print("[PLAN] per-axis feature selection, URL representation, balance, optimizer, learning, sampling, cleaning; winner inferred only after completed validation runs")
        return
    root = r.out / "pilot"
    winner = best_candidate(completed_runs(root), focus, a.reference, a.seed, baseline=True)
    if winner is None:
        print("[SKIP] No matched classical baseline; run --phase models first.")
        return
    mid = winner["model"]
    axes = CONFIG["compact_axes"]
    # R01/F00/H00/B00 is the common control for representation, selection,
    # and balance. No incompatible representation x selector product.
    for axis in ("selection", "representations", "balance"):
        values = ["all"] if a.wide else axes[axis]
        options = replace_option(base_options(winner), axis, values)
        r.benchmark(f"axis_{axis}_{mid}", pilot, root, [focus], [a.reference], [mid], a.technique_seconds, options=options)
    candidate = best_candidate(completed_runs(root), focus, a.reference, a.seed, model=mid) or winner
    # Optimization only for the best eligible pipeline so far; it does not
    # multiply all preprocessing variants. The benchmark records incompatibility.
    options = replace_option(base_options(candidate), "methods", ["all"] if a.wide else axes["methods"])
    r.benchmark(f"axis_methods_{mid}", pilot, root, [focus], [a.reference], [mid], a.technique_seconds, options=options)
    candidate = best_candidate(completed_runs(root), focus, a.reference, a.seed, model=mid) or candidate
    write_json(r.out / "pipeline_selection.json", {"rule": "Highest validation F1 among tested compatible configurations of the selected classical model, identical full pilot train/validation/test membership and fixed threshold policy; test metrics not used", "candidate": pipeline(candidate)})
    # Learning curves deliberately hold H00 constant: do not redo search per fraction.
    learning_base = replace_option(base_options(candidate), "methods", ["H00"])
    for axis in ("learning", "sampling"):
        values = ["all"] if a.wide else axes[axis]
        opts = replace_option(learning_base, axis, values)
        if axis == "sampling":
            opts = replace_option(opts, "learning", ["L06", "L10"])
        r.benchmark(f"axis_{axis}_{mid}", pilot, root, [focus], [a.reference], [mid], a.technique_seconds, options=opts)
    # Cleaning affects the actual population, so compare descriptively, not by
    # choosing the policy that happens to have the highest test score.
    r.benchmark(f"axis_cleaning_{mid}", pilot, root, [focus], [a.reference], [mid], a.technique_seconds, options=["--cleaning", "raw", "conflict_free", "deduplicated"])


def run_final(r, pilot, full_input, focus):
    a = r.a
    if a.plan:
        print("[PLAN] freeze validation-selected classical pipeline; save pilot fallback; evaluate selected full source and save a deployable artifact")
        return
    rows = completed_runs(r.out / "pilot")
    anchor = best_candidate(rows, focus, a.reference, a.seed, baseline=True)
    if anchor is None:
        print("[SKIP] No valid candidate for demo; run models first.")
        return
    chosen = choose_demo(rows, focus, a.reference, a.seed) or anchor
    write_json(r.out / "frozen_demo_candidate.json", {"selection_rule": "Validation F1 only, within a matched pilot holdout", "candidate": pipeline(chosen), "note": "The subsequent full dataset contains the pilot sample; final metrics are not a blind independent external confirmation."})
    save_pilot_demo(r, pilot, focus, chosen)
    # Only the selected complete source is loaded, not five full dataframes.
    r.benchmark("final_full_" + chosen["model"], full_input, r.out / "final", [focus], [a.reference], [chosen["model"]], a.final_seconds, full=True, isolate=True, options=base_options(chosen))
    # Baseline on the identical full partition for an interpretable improvement.
    if any(chosen.get(k) != v for k, v in BASE.items()):
        r.benchmark("final_baseline_" + chosen["model"], full_input, r.out / "final", [focus], [a.reference], [chosen["model"]], a.final_seconds, isolate=True)


def run_advanced(r, full_input, focus):
    a = r.a
    if not a.advanced and not a.llm and not a.advanced_models and a.phase != "advanced":
        return
    mids = list(dict.fromkeys((CONFIG["advanced_models"] if a.advanced or a.phase == "advanced" else []) + (CONFIG["llm_models"] if a.llm else [])))
    if a.advanced_models:
        mids = a.advanced_models
    data = r.out / "advanced_cohort/data"
    if not a.plan:
        data = prepare_pilot(full_input, r.out / "advanced_cohort", [focus], a.advanced_rows, a.seed)
    output = r.out / "advanced"
    controls = ["M01"]
    if not a.plan:
        chosen = choose_demo(completed_runs(r.out / "pilot"), focus, a.reference, a.seed, baseline_only=True)
        if chosen and chosen["model"] not in controls:
            controls.append(chosen["model"])
    r.benchmark("advanced_controls", data, output, [focus], [a.reference], controls, a.task_seconds)
    for mid in mids:
        if mid.startswith("O") and not a.plan and not r.start_ollama():
            append_json(r.out / "task_log.jsonl", {"task": f"advanced_{mid}", "status": "not_run_dependency", "reason": "Ollama not installed or server not ready"})
            continue
        weights = r.out / "weights" / f"{mid}.json"
        cmd = [sys.executable, "scripts/download_extended.py", "--models", mid, "--output", weights]
        if a.offline:
            cmd += ["--offline"]
        ok = r.task("weights_" + mid, cmd, a.download_seconds)
        if ok or a.plan:
            r.benchmark("advanced_" + mid, data, output, [focus], [a.reference], [mid], a.advanced_seconds, options=["--extended-checkpoints", weights])


def demo_artifact(out: Path):
    frozen = out / "frozen_demo_candidate.json"
    if frozen.is_file():
        c = json.loads(frozen.read_text())["candidate"]
    else:
        early = out / "early_demo_candidate.json"
        c = json.loads(early.read_text())["candidate"] if early.is_file() else None
    if not c:
        return None
    keys = ["model", "profile", "selection", "optimization_id", "balance_id", "dataset", "strategy", "seed"]
    for scope in ("final", "pilot_demo"):
        rows = [r for r in completed_runs(out / scope) if all(r.get(k) == c.get(k) for k in keys) and r.get("storage") == "full"]
        for r in sorted(rows, key=rank_key):
            path = out / scope / "runs" / r["fingerprint"] / "model.joblib"
            if path.is_file():
                return scope, path, r
    # Earlier baseline demo remains useful if the final candidate timed out.
    early = out / "early_demo_candidate.json"
    if early.is_file():
        e = json.loads(early.read_text())["candidate"]
        for r in completed_runs(out / "pilot_demo"):
            if all(r.get(k) == e.get(k) for k in keys) and r.get("storage") == "full":
                path = out / "pilot_demo" / "runs" / r["fingerprint"] / "model.joblib"
                if path.is_file():
                    return "pilot_demo", path, r
    return None


def run_demo(out: Path, urls: list[str]):
    import joblib
    from phishing.ml.evaluation import scores
    artifact = demo_artifact(out)
    if artifact is None:
        print("[DEMO] No trained model artifact available. Run --phase final or --phase all.")
        return False
    scope, path, metrics = artifact
    # Only load a locally generated, registry-confirmed artifact, never a download.
    bundle = joblib.load(path)
    values, kind = scores(bundle["estimator"], urls)
    result = {"scope": scope, "model_path": str(path), "model": metrics["model"], "fingerprint": metrics["fingerprint"], "threshold": float(bundle["threshold"]), "score_kind": kind, "examples_are_illustrative": True, "predictions": [{"url": url, "label": int(value >= bundle["threshold"]), "prediction": "phishing" if value >= bundle["threshold"] else "legitimate", "score": float(value)} for url, value in zip(urls, values)]}
    write_json(out / "evidence/demo_predictions.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["all", "prepare", "strategies", "models", "techniques", "final", "advanced", "report", "demo"], default="all")
    p.add_argument("--output", type=Path, default=Path("results/thursday"))
    p.add_argument("--input-dir", type=Path, default=Path("data/interim"))
    p.add_argument("--datasets", nargs="+", default=["all"])
    p.add_argument("--focus", default="hannousse", choices=SOURCES)
    p.add_argument("--strategies", nargs="+", default=["all"])
    p.add_argument("--reference", choices=REFS, default=CONFIG["default_reference"], help="One holdout for comparable model/technique selection; not chosen by highest test F1")
    p.add_argument("--strategy-models", nargs="+", default=CONFIG["strategy_models"])
    p.add_argument("--models", nargs="+", default=CONFIG["model_order"])
    p.add_argument("--pilot-rows", type=int, default=CONFIG["pilot_rows_per_source"])
    p.add_argument("--advanced-rows", type=int, default=CONFIG["advanced_rows_per_source"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--jobs", type=int, default=int(os.environ.get("CPU_JOBS", "4")))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--hours", type=float, default=16)
    p.add_argument("--strategy-seconds", type=int, default=240)
    p.add_argument("--task-seconds", type=int, default=240)
    p.add_argument("--cross-seconds", type=int, default=600)
    p.add_argument("--technique-seconds", type=int, default=600)
    p.add_argument("--search-seconds", type=int, default=180)
    p.add_argument("--final-seconds", type=int, default=1800)
    p.add_argument("--advanced-seconds", type=int, default=900)
    p.add_argument("--download-seconds", type=int, default=900)
    p.add_argument("--advanced", action="store_true", help="Add small DistilBERT + MiniLM matched benchmark after the core demo")
    p.add_argument("--llm", action="store_true", help="Add QLoRA and 3 small Ollama experiments on the separate advanced cohort")
    p.add_argument("--advanced-models", nargs="+", help="Explicit extended catalog IDs")
    p.add_argument("--offline", action="store_true", help="Use cached weights for optional advanced studies")
    p.add_argument("--wide", action="store_true", help="All configured IDs per axis, still with task budgets; never factorial")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--plan", action="store_true", help="Show commands only, no preparation/training/downloads")
    p.add_argument("--urls", nargs="+", default=SAFE_URLS)
    a = p.parse_args()
    os.chdir(ROOT)
    a.output, a.input_dir = a.output.resolve(), a.input_dir.resolve()
    if min(a.pilot_rows, a.advanced_rows, a.jobs, a.epochs, a.batch, a.trials, a.top, a.hours, a.strategy_seconds, a.task_seconds, a.cross_seconds, a.technique_seconds, a.search_seconds, a.final_seconds, a.advanced_seconds, a.download_seconds) <= 0 or a.pilot_rows < 20 or a.advanced_rows < 20:
        p.error("Positive budgets; pilot rows at least 20")
    if a.strategies != ["all"] and not set(a.strategies) <= set(STRATEGIES):
        p.error("Unknown strategy ID")
    if not set(a.models + a.strategy_models) <= set(CONFIG["model_order"]):
        p.error("Use original catalog IDs in --models/--strategy-models; --advanced-models for extended")
    names = SOURCES if a.datasets == ["all"] else list(dict.fromkeys(a.datasets))
    if not set(names) <= set(SOURCES) or a.focus not in names:
        p.error("Choose configured source IDs including --focus")
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "thursday.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("Another Thursday campaign owns this output directory")
        if a.phase == "demo":
            return 0 if run_demo(a.output, a.urls) else 1
        from thursday_report import report
        if a.phase == "report":
            report(a.output)
            return 0
        r = Runner(a)
        try:
            if not a.plan:
                if a.device == "cuda" and a.phase != "prepare":
                    import torch
                    if not torch.cuda.is_available():
                        p.error("CUDA unavailable: repair PyTorch or choose --device cpu")
                    print("[GPU]", torch.cuda.get_device_name(0), flush=True)
                missing = [n for n in names if not (a.input_dir / f"{n}.csv").is_file()]
                if missing and a.input_dir == (ROOT / "data/interim").resolve():
                    r.task("prepare_local_data", [sys.executable, "scripts/prepare_data.py", "--dataset", *missing], a.final_seconds)
                missing = [n for n in names if not (a.input_dir / f"{n}.csv").is_file()]
                if missing and not a.allow_partial:
                    raise SystemExit(f"Missing canonical datasets: {missing}. Prepare local datasets or explicitly use --allow-partial.")
                names = [n for n in names if n not in missing]
                if a.focus not in names:
                    raise SystemExit("The focus dataset is unavailable; choose --focus explicitly")
                settings = {k: getattr(a, k) for k in ("seed", "jobs", "epochs", "batch", "trials", "search_seconds", "device")}
                setting_path = a.output / "controlled_settings.json"
                if setting_path.is_file() and json.loads(setting_path.read_text()) != settings:
                    raise SystemExit("Comparison settings changed (jobs/seed/epochs/batch/trials/device/search budget). Use the same values or a new --output.")
                pilot = prepare_pilot(a.input_dir, a.output / "pilot_cohort", names, a.pilot_rows, a.seed)
                write_json(setting_path, settings)
                write_json(a.output / "last_arguments.json", {**vars(a), "active_sources": names, "missing_sources": missing})
            else:
                pilot = a.output / "pilot_cohort/data"
            if a.phase in {"all", "strategies"}:
                run_strategies(r, pilot, names, a.focus)
            if a.phase in {"all", "models"}:
                run_models(r, pilot, names, a.focus)
                if not a.plan:
                    early = choose_demo(completed_runs(a.output / "pilot"), a.focus, a.reference, a.seed, baseline_only=True)
                    if early:
                        write_json(a.output / "early_demo_candidate.json", {"candidate": pipeline(early)})
                        save_pilot_demo(r, pilot, a.focus, early)
            if a.phase in {"all", "techniques"}:
                run_techniques(r, pilot, a.focus)
            if a.phase in {"all", "final"}:
                run_final(r, pilot, a.input_dir, a.focus)
            if a.phase in {"all", "advanced"}:
                run_advanced(r, a.input_dir, a.focus)
            if a.phase in {"all", "final"} and not a.plan:
                if not run_demo(a.output, a.urls):
                    return 2
        finally:
            r.close()
            if not a.plan:
                report(a.output)
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
