"""Export only completed, registry-confirmed evidence for the deadline benchmark."""
from __future__ import annotations

import json
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thursday_benchmark import (
    AXIS_FIELDS, BASE, CONFIG, STRATEGIES,
    completed_runs, demo_artifact, eligible, matched, rank_key,
)

METRICS = ["validation_f1", "validation_recall", "validation_fpr", "f1", "f2", "accuracy", "balanced_accuracy", "precision", "recall", "fpr", "mcc", "roc_auc", "average_precision", "training_time_s", "optimization_time_s", "inference_ms_per_url", "throughput_urls_s", "peak_ram_mb", "gpu_peak_allocated_mib"]
SCOPE = {"pilot": "Muestra piloto real", "pilot_demo": "Demo entrenada sobre piloto", "final": "Fuente completa seleccionada", "advanced": "Muestra avanzada real (distinta del piloto principal)"}
AXIS_CONTROL = {"selection": "F00", "profile": "R01", "optimization_id": "H00", "balance_id": "B00", "learning_id": "L00", "sampling_id": "P00"}
CONFIG_FIELDS = {"selection": "feature_config", "profile": "representation_config", "optimization_id": "optimization_config"}
PROTOCOL = ["dataset", "target", "strategy", "cleaning", "seed", "outer_fold", "outer_folds", "ratio", "overlap_policy", "sampling_seed", "cohort_fingerprint", "validation_partition_fingerprint", "test_partition_fingerprint", "threshold_policy", "epochs", "jobs", "trials", "folds", "scoring"]


def load_json(path, default):
    return json.loads(path.read_text()) if path.is_file() else default


def read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def scalar_record(record):
    row = {k: v for k, v in record.items() if not isinstance(v, (dict, list))}
    for k in ("feature_config", "representation_config", "optimization_config", "best_params", "resources"):
        row[k] = json.dumps(record.get(k, {}), sort_keys=True, default=str)
    row["fixed_test_f1"] = record.get("fixed_threshold_metrics", {}).get("f1")
    return row


def write_table(df, path, columns=None):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df, columns=columns)
    df.to_csv(path, index=False)
    return df


def baseline(r):
    return all(r.get(k) == v for k, v in BASE.items()) and r.get("learning_id") == "L00" and r.get("sampling_id") == "P00" and not r.get("subsampled")


def group_summary(df, dims, metrics):
    if df.empty:
        return pd.DataFrame(columns=dims + ["completed_runs"])
    df = df.copy()
    for k in dims:
        if k not in df:
            df[k] = None
    usable = [k for k in metrics if k in df]
    for k in usable:
        df[k] = pd.to_numeric(df[k], errors="coerce")
    grouped = df.groupby(dims, dropna=False, sort=True)
    result = grouped.size().rename("completed_runs").to_frame()
    if usable:
        stats = grouped[usable].agg(["mean", "std"])
        stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
        result = result.join(stats)
    return result.reset_index()


def canonical(r, key):
    x = r.get(key)
    return json.dumps(x, sort_keys=True, default=str) if isinstance(x, (dict, list)) else x


def paired_axis(rows, axis):
    """Change exactly one axis; learning/sampling intentionally change train membership."""
    control = AXIS_CONTROL[axis]
    keys = list(dict.fromkeys(PROTOCOL + ["model", *AXIS_CONTROL, "actual_train_hash", *CONFIG_FIELDS.values()]))
    keys = [k for k in keys if k not in {axis, CONFIG_FIELDS.get(axis)}]
    if axis in {"learning_id", "sampling_id"}:
        keys.remove("actual_train_hash")
    groups = {}
    for r in rows:
        required = ["validation_partition_fingerprint", "test_partition_fingerprint", "actual_train_hash"]
        if not all(r.get(k) for k in required) or r.get("validation_f1") is None or r.get("f1") is None:
            continue
        groups.setdefault(tuple(canonical(r, k) for k in keys), []).append(r)
    results = []
    for group in groups.values():
        controls = [r for r in group if r.get(axis) == control]
        # Do not silently choose between multiple possible controls.
        if len(controls) != 1:
            continue
        base = controls[0]
        for r in group:
            if r.get(axis) == control:
                continue
            results.append({"axis": axis, "control": control, "candidate": r.get(axis), "model": r.get("model"), "dataset": r.get("dataset"), "strategy": r.get("strategy"), "seed": r.get("seed"), "outer_fold": r.get("outer_fold"), "control_fingerprint": base["fingerprint"], "candidate_fingerprint": r["fingerprint"], "validation_f1_control": base["validation_f1"], "validation_f1_candidate": r["validation_f1"], "delta_validation_f1": r["validation_f1"] - base["validation_f1"], "test_f1_control": base["f1"], "test_f1_candidate": r["f1"], "delta_test_f1_descriptive": r["f1"] - base["f1"], "train_rows_control": base.get("effective_train_size"), "train_rows_candidate": r.get("effective_train_size"), "delta_training_seconds": (r.get("training_time_s") or 0) - (base.get("training_time_s") or 0), "candidate_optimization_seconds": r.get("optimization_time_s"), "threshold_policy": r.get("threshold_policy")})
    return pd.DataFrame(results, columns=["axis", "control", "candidate", "model", "dataset", "strategy", "seed", "outer_fold", "control_fingerprint", "candidate_fingerprint", "validation_f1_control", "validation_f1_candidate", "delta_validation_f1", "test_f1_control", "test_f1_candidate", "delta_test_f1_descriptive", "train_rows_control", "train_rows_candidate", "delta_training_seconds", "candidate_optimization_seconds", "threshold_policy"])


def save_heatmap(df, row, col, metric, path, title):
    if df.empty or metric not in df:
        return
    mat = df.pivot_table(index=row, columns=col, values=metric, aggfunc="mean")
    if mat.empty:
        return
    mat.to_csv(path.with_suffix(".csv"))
    arr = np.ma.masked_invalid(mat.to_numpy(float))
    fig, ax = plt.subplots(figsize=(max(7, len(mat.columns) * .75), max(4, len(mat) * .28)))
    img = ax.imshow(arr, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(mat.index)), mat.index)
    ax.set_title(title)
    fig.colorbar(img, ax=ax, label=metric)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def strategy_coverage(pilot, sources, strategy_models, attempted):
    rows = []
    names = sources + (["combined"] if len(sources) > 1 else [])
    for strategy in STRATEGIES:
        for dataset in names:
            for model in strategy_models:
                structural = (strategy == "S16" and dataset != "phreshphish") or (strategy == "S17" and (dataset == "combined" or len(sources) < 2)) or (strategy == "S18" and dataset != "combined")
                done = [r for r in pilot if r.get("strategy") == strategy and r.get("dataset") == dataset and r.get("model") == model and baseline(r) and r.get("cleaning") == "deduplicated"]
                status = "completed_at_least_one" if done else "structural_not_applicable" if structural else "no_completed_result" if strategy in attempted else "not_requested"
                rows.append({"strategy": strategy, "strategy_name": STRATEGIES[strategy], "dataset": dataset, "model": model, "status": status, "completed_runs": len(done), "target_folds_completed": len({(r.get('target'), r.get('outer_fold')) for r in done})})
    return pd.DataFrame(rows)


def plot_screen(rows, folder):
    if rows.empty:
        return
    d = rows.sort_values("validation_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(4, .29 * len(d))))
    ax.barh(d.model, d.validation_f1, label="Validation F1")
    ax.scatter(d.f1, d.model, color="black", s=14, label="Test F1 (descriptive)")
    ax.set_xlim(0, 1.03)
    ax.set_title("Pilot model comparison — identical reference split")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(folder / "model_screen.png", dpi=170)
    plt.close(fig)


def plot_axes(axis, d, folder):
    if d.empty:
        return
    if axis == "learning_id":
        # Distinguish each controlled learning curve, not a pooled line.
        curves = d.groupby(["control_fingerprint", "model"], dropna=False)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, ((_, mid), g) in enumerate(curves):
            points = [(g.train_rows_control.iloc[0], g.validation_f1_control.iloc[0]), *zip(g.train_rows_candidate, g.validation_f1_candidate)]
            points.sort()
            ax.plot([x for x, _ in points], [y for _, y in points], "o-", label=f"{mid} / cohort {i+1}")
        ax.set_xlabel("Effective training rows")
        ax.set_ylabel("Validation F1")
        ax.set_ylim(0, 1.03)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / "learning_curves.png", dpi=170)
        plt.close(fig)
        return
    values = d.groupby("candidate").delta_validation_f1.mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3.2, len(values) * .35)))
    ax.barh(values.index, values.values)
    ax.axvline(0, color="black", linewidth=.8)
    ax.set_xlabel("Delta validation F1 against matched control")
    ax.set_title(axis)
    fig.tight_layout()
    fig.savefig(folder / f"paired_{axis}.png", dpi=170)
    plt.close(fig)


def final_plots(metrics, folder):
    keys = ("tn", "fp", "fn", "tp")
    if all(k in metrics for k in keys):
        arr = np.array([[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]])
        fig, ax = plt.subplots(figsize=(4.8, 4.4))
        img = ax.imshow(arr, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(arr[i,j]), ha="center", va="center", color="white" if arr[i,j] > arr.max()/2 else "black")
        ax.set_xticks([0,1],["Legitimate","Phishing"])
        ax.set_yticks([0,1],["Legitimate","Phishing"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        fig.colorbar(img, ax=ax)
        fig.tight_layout()
        fig.savefig(folder / "demo_confusion_matrix.png", dpi=170)
        plt.close(fig)
    for key, x, y, metric in [("roc", "fpr", "tpr", "roc_auc"), ("pr", "recall", "precision", "average_precision")]:
        values = metrics.get(key)
        if not values or metrics.get(metric) is None:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(values[x], values[y], label=f"{metric}: {metrics[metric]:.3f}")
        if key == "roc":
            ax.plot([0,1],[0,1],"--",color="gray")
        ax.set_xlabel(x.upper())
        ax.set_ylabel(y.upper())
        ax.set_xlim(0,1)
        ax.set_ylim(0,1.03)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f"demo_{key}.png", dpi=170)
        plt.close(fig)


def report(out: Path):
    folder = out / "evidence"
    figdir = folder / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    # Prevent old figures/tables from falsely appearing as current results.
    for old in figdir.glob("*.png"):
        old.unlink()
    for old in figdir.glob("*.csv"):
        old.unlink()
    args = load_json(out / "last_arguments.json", {})
    tasks = read_jsonl(out / "task_log.jsonl")
    write_table(tasks, folder / "task_status.csv")
    latest_tasks = {}
    for t in tasks:
        latest_tasks[t.get("task")] = t
    write_table(list(latest_tasks.values()), folder / "task_status_latest.csv")
    all_rows = []
    by_scope = {}
    registry = []
    issues = []
    for scope in SCOPE:
        root = out / scope
        rows = completed_runs(root)
        by_scope[scope] = rows
        for r in rows:
            all_rows.append({"scope": scope, **scalar_record(r)})
        if (root / "experiments.sqlite").is_file():
            with sqlite3.connect(f"file:{root/'experiments.sqlite'}?mode=ro", uri=True, timeout=10) as con:
                registry.extend({"scope": scope, "status": status, "count": int(n)} for status, n in con.execute("SELECT status, COUNT(*) FROM experiments GROUP BY status"))
        issues.extend({"scope": scope, **r} for r in read_jsonl(root / "issues.jsonl"))
    write_table(all_rows, folder / "all_completed_runs.csv")
    write_table(registry, folder / "registry_status.csv", ["scope", "status", "count"])
    write_table(issues, folder / "issues.csv")
    pilot = by_scope["pilot"]
    b = [r for r in pilot if baseline(r) and r.get("cleaning") == "deduplicated"]
    bdf = pd.DataFrame([scalar_record(r) for r in b])
    focus = args.get("focus", "hannousse")
    reference = args.get("reference", "S06")
    seed = args.get("seed", 42)
    sm = args.get("strategy_models", CONFIG["strategy_models"])
    sources = args.get("active_sources", [])
    attempted = {t["task"].split("_",1)[1] for t in tasks if t.get("task", "").startswith("strategy_")}
    strategy_rows = [r for r in b if r.get("model") in sm]
    sdf = pd.DataFrame([scalar_record(r) for r in strategy_rows])
    overlaps = ["train_test_domain_group_overlap", "train_validation_domain_group_overlap", "validation_test_domain_group_overlap", "train_test_url_hash_overlap", "train_test_hostname_overlap"]
    strategy_summary = group_summary(sdf, ["strategy", "dataset", "target", "model"], [*METRICS, *overlaps])
    write_table(strategy_summary, folder / "strategy_summary.csv")
    write_table(strategy_coverage(b, sources, sm, attempted), folder / "strategy_coverage.csv")
    if not sdf.empty:
        save_heatmap(sdf.loc[sdf.model.eq("M01")], "strategy", "dataset", "validation_f1", figdir / "strategy_validation_f1.png", "Pilot protocols: descriptive validation F1 (M01)")
    diag = []
    for file in sorted((out / "pilot/splits").glob("*/summary.json")):
        diag.append(load_json(file, {}))
    write_table(diag, folder / "split_diagnostics.csv")
    # Only the M01 anchor's exact partition is used for model selection charts.
    anchors = [r for r in eligible(b, focus, reference, seed, baseline=True) if r["model"] == "M01"]
    screen = []
    if anchors:
        anchor = sorted(anchors, key=lambda x: x["fingerprint"])[0]
        candidates = [r for r in b if r.get("dataset") == focus and r.get("strategy") == reference and r.get("seed") == seed and r.get("outer_fold") == 0 and r.get("threshold_policy") == "validation_f1" and r.get("validation_f1") is not None]
        screen = sorted(matched(candidates, anchor), key=rank_key)
    screen_df = write_table([scalar_record(r) for r in screen], folder / "model_screen.csv")
    plot_screen(screen_df, figdir)
    expected_models = args.get("models", CONFIG["model_order"])
    model_coverage = [{"model": mid, "status": "completed" if any(r.get("model") == mid for r in screen) else "no_matching_completed_result", "dataset": focus, "reference": reference} for mid in dict.fromkeys(["M01", *expected_models])]
    write_table(model_coverage, folder / "model_coverage.csv")
    write_table(group_summary(bdf, ["dataset", "strategy", "model"], METRICS), folder / "baseline_by_dataset.csv")
    # Different test sets are not paired comparisons; figures explicitly say descriptive.
    if not bdf.empty:
        save_heatmap(bdf.loc[bdf.strategy.eq(reference)], "model", "dataset", "f1", figdir / "model_dataset_test_f1.png", "Pilot datasets: descriptive test F1")
    pairs = []
    for axis in AXIS_CONTROL:
        d = paired_axis(pilot, axis)
        write_table(d, folder / f"paired_{axis}.csv")
        plot_axes(axis, d, figdir)
        if not d.empty:
            pairs.append(d)
    write_table(pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame(), folder / "paired_techniques.csv")
    technique_rows = [r for r in pilot if r.get("dataset") == focus and r.get("strategy") == reference and r.get("seed") == seed]
    write_table([scalar_record(r) for r in technique_rows], folder / "technique_runs.csv")
    coverage_rows = []
    for option, field in AXIS_FIELDS.items():
        if option == "selection":
            catalog = list(load_json(Path(__file__).resolve().parents[1] / "configs/feature_selection.json", {})["methods"])
        elif option == "representations":
            catalog = list(load_json(Path(__file__).resolve().parents[1] / "configs/representations.json", {})["representations"])
        elif option == "methods":
            catalog = list(load_json(Path(__file__).resolve().parents[1] / "configs/optimization.json", {})["methods"])
        elif option == "balance":
            catalog = [f"B{i:02d}" for i in range(20)]
        elif option == "learning":
            catalog = [x["id"] for x in load_json(Path(__file__).resolve().parents[1] / "configs/learning_curves.json", {})["configurations"]]
        else:
            catalog = [x["id"] for x in load_json(Path(__file__).resolve().parents[1] / "configs/sampling.json", {})["policies"]]
        for identifier in catalog:
            actual = sum(x.get(field) == identifier for x in technique_rows)
            coverage_rows.append({"axis": option, "id": identifier, "requested_by_profile": bool(args.get("wide") or identifier in CONFIG["compact_axes"][option]), "completed_focus_runs": actual, "status": "completed_at_least_one" if actual else "no_completed_result"})
    write_table(coverage_rows, folder / "technique_coverage.csv")
    write_table(group_summary(pd.DataFrame([scalar_record(r) for r in pilot]), ["dataset", "strategy", "cleaning", "model"], METRICS), folder / "cleaning_descriptive.csv")
    advanced = by_scope["advanced"]
    write_table([scalar_record(r) for r in advanced], folder / "advanced_comparison.csv")
    write_table([scalar_record(r) for r in by_scope["final"]], folder / "final_metrics.csv")
    demo = demo_artifact(out)
    if demo:
        scope, path, result = demo
        final_plots(result, figdir)
        write_table([{"scope": scope, "model_path": str(path), **scalar_record(result)}], folder / "demo_model_metrics.csv")
    else:
        write_table([], folder / "demo_model_metrics.csv", ["scope", "model_path", "model", "f1"])
    selection = load_json(out / "frozen_demo_candidate.json", {})
    sampling = load_json(out / "pilot_cohort/sampling_manifest.json", {})
    sizes = sampling.get("datasets", {})
    md = ["# ML-PUD — Evidencias para la entrega", "", "## Estado real", "", f"Tareas registradas: {len(tasks)}. Estado de la última ejecución por tarea: {dict(Counter(t.get('status') for t in latest_tasks.values()))}.", "", "| Alcance | Experimentos completados registrados en el cohort actual |", "|---|---:|"]
    md += [f"| {label} | {len(by_scope[k])} |" for k, label in SCOPE.items()]
    md += ["", "Los estados de registro y tareas son distintos: una tarea puede agotar su tiempo después de producir experimentos válidos. Solo se exportan métricas con registro completado y huella coincidente. Una celda sin resultado NO representa F1=0.", "", "## Datos utilizados", "", "| Fuente | Filas originales | Filas piloto |", "|---|---:|---:|"]
    md += [f"| {n} | {v['original_rows']} | {v['pilot_rows']} |" for n,v in sizes.items()]
    md += ["", "Muestreo piloto determinista, estratificado por etiqueta y partición original. Se conservan fechas y URLs; el piloto no equivale al conjunto completo. Las estrategias oficiales y temporales solo se ejecutan si las fuentes y metadatos lo permiten.", "", "## Evaluación de protocolos", "", f"Protocolo de referencia solicitado: **{reference}** ({STRATEGIES.get(reference, '')}). Fuente de selección: **{focus}**. Semilla: {seed}.", "", "Consultar `strategy_summary.csv`, `strategy_coverage.csv` y `split_diagnostics.csv`. No se selecciona una estrategia por maximizar F1: las estrategias cambian la población de evaluación. S06/S10 estiman generalización a dominios; S13–S15 requieren fechas; S17–S18 evalúan transferencia externa. Los resultados entre protocolos son descriptivos.", "", "## Selección del modelo", "", "`model_screen.csv` contiene candidatos sobre la misma partición y control M01. La selección automática usa exclusivamente F1 de validación, no F1 de test. Las técnicas se estudian de una en una con controles fijos, y la optimización se aplica a la configuración compatible elegida; no se explora el producto factorial.", ""]
    if selection:
        c = selection["candidate"]
        md += [f"Candidato congelado: **{c['model']} / {c['profile']} / {c['selection']} / {c['optimization_id']} / {c['balance_id']}**; F1 de validación piloto: {c['validation_f1']:.4f}.", ""]
    if demo:
        scope, path, result = demo
        md += ["## Demo disponible", "", f"Origen: **{SCOPE[scope]}**. Modelo: `{result['model']}`. Huella: `{result['fingerprint']}`. F1 test: {result['f1']:.4f}; Recall test: {result['recall']:.4f}; FPR test: {result['fpr']:.4f}.", "", f"Artefacto: `{path}`. Las predicciones de ejemplo están en `demo_predictions.json` si se ejecutó la demo. Las URLs de ejemplo son ilustrativas y no se visitan.", ""]
    else:
        md += ["## Demo", "", "Todavía no existe un modelo serializado y completado para la demo. No se inventan predicciones.", ""]
    md += ["## Limitaciones", "", "- La evaluación de fuente completa posterior al piloto no es una confirmación externa ciega: el conjunto completo contiene muestras del piloto. No afirmar independencia estadística entre ambas campañas.", "- La selección para la demo se restringe a los modelos desplegables previstos por el ejecutor; se consideran modelos clásicos y NLP/recuperación serializables. Las redes profundas y LLM se informan aparte. Los modelos avanzados se comparan solo dentro de su propia muestra con M01 y no se mezclan en el ranking principal.", "- Las diferencias por parejas solo se calculan cuando se encuentra un control compatible. El informe de cobertura distingue ausencia de evidencia, no ejecución, incompatibilidad estructural y resultados completados. Las causas concretas están en `issues.csv` y `task_status_latest.csv`.", "- Los límites de tiempo pueden dejar variantes sin ejecutar. No se afirma que todas las combinaciones sean aplicables o estén completas.", "", "## Reproducción", "", "Consultar `last_arguments.json`, `pilot_cohort/sampling_manifest.json`, `task_status.csv`, `logs/`, `runs/` y las huellas de particiones. Ejecutar `bash scripts/run_thursday.sh --phase report` para regenerar el informe sin entrenar.", ""]
    (folder / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[EVIDENCE] {folder} | completed={len(all_rows)} | demo={'yes' if demo else 'no'}", flush=True)
