"""Log a probe's results to Weights & Biases (project av-integration): config, per-question table, summary metrics
from that table, and the raw output files as an artifact. Reads the files a probe wrote; runs no model.

Runs:
  probe-<family>        probe_results/<family>/*.csv + probe_items/<family>.jsonl, for avqa_val, s1_swap, s2_distract,
                        s3_shift, s3_splice, s4_ave (probing/items.py, 7B probes)
  phaseA-baselines      analysis/phaseA/*.csv (analysis/dataset_stats.py, analysis/av_relations.py)
  phaseB-embeddings     analysis/phaseB/*.csv (analysis/embeddings.py, analysis/phase_b.py)
  avqa-shortcut-filter  analysis/filter/*.csv (analysis/shortcut_filter.py)
  avqa-hard-judge       hardset/judge.csv (hardset/describe.py, hardset/judge.py)
  avhbench-probe     <AV_DATA_ROOT>/avhbench/probe.csv + probe_summary.json      (probing/yesno.py)
  dailyomni-probe    <AV_DATA_ROOT>/dailyomni/probe.csv + probe_summary.json     (probing/mcq.py)
  worldsense-probe   <AV_DATA_ROOT>/worldsense/probe.csv + probe_summary.json    (probing/mcq.py)

Usage: python -I src/wandb_log.py <run name> [<run name> ...]
"""
import json
import sys
from pathlib import Path

import pandas as pd
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablations.inputs import CONDITIONS  # noqa: E402
from models.qwen25_probes import PROBES  # noqa: E402
from models.qwen_omni import MODEL  # noqa: E402
from paths import data_root, dataset_dir  # noqa: E402
from probing import mcq, yesno  # noqa: E402
from probing.scoring import solved  # noqa: E402

PROJECT = "av-integration"
SOLVED_RULE = "gold in >= 3 of 4 cyclic choice orderings (all orderings for 2-3 choices)"
FAMILY_GROUPS = {"avqa_val": ["question_type"], "s1_swap": ["condition", "question_kind"],
                 "s2_distract": ["n_visible_distractors"], "s3_shift": ["condition"], "s3_splice": ["condition"],
                 "s4_ave": ["condition"]}


def table(df: pd.DataFrame) -> wandb.Table:
    """W&B tables need scalar cells: lists and dicts become JSON strings."""
    df = df.copy()
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return wandb.Table(dataframe=df.reset_index(drop=True))


def log_run(name: str, group: str, config: dict, tables: dict, summary: dict, files: list[Path], notes: str) -> None:
    run = wandb.init(project=PROJECT, name=name, group=group, job_type="analysis", config=config, notes=notes,
                     reinit="finish_previous")
    run.log({k: table(v) for k, v in tables.items()})
    run.summary.update(summary)
    art = wandb.Artifact(f"{name}-files", type="results")
    for f in files:
        art.add_file(str(f))
    run.log_artifact(art)
    print(f"{name}: {run.url}", flush=True)
    run.finish()


def probe_family(family: str) -> None:
    root = data_root()
    with open(root / "probe_items" / f"{family}.jsonl") as f:
        items = pd.DataFrame([json.loads(line) for line in f])
    meta = pd.json_normalize(items["meta"]).add_prefix("meta.")
    df = pd.concat([items.drop(columns=["meta", "video"]), meta], axis=1)
    files = [root / "probe_items" / f"{family}.jsonl"]
    for probe in PROBES:
        p = root / "probe_results" / family / f"{probe}.csv"
        if not p.exists():
            continue
        files.append(p)
        r = pd.read_csv(p)[["item_id", "k", "n_correct", "p_gold_mean"]]
        r[f"solved.{probe}"] = [solved(n, k) for n, k in zip(r.n_correct, r.k)]
        r = r.rename(columns={"n_correct": f"n_correct.{probe}", "p_gold_mean": f"p_gold.{probe}"})
        df = df.merge(r.drop(columns=["k"]), on="item_id", how="left")
    scols = [c for c in df.columns if c.startswith("solved.")]
    summary = {"n_items": len(df), **{f"overall/{c}": round(float(df[c].mean()), 4) for c in scols}}
    groups = [f"meta.{g}" for g in FAMILY_GROUPS[family]]
    by = df.groupby(groups)[scols].mean().round(4).reset_index()
    by.insert(len(groups), "n", df.groupby(groups).size().values)
    for _, row in by.iterrows():
        key = "/".join(str(row[g]) for g in groups)
        summary.update({f"{key}/{c}": row[c] for c in scols})
    log_run(f"probe-{family}", "probe-v1",
            {"family": family, "probes": {p: m for p, (m, _, _) in PROBES.items()}, "n_frames": 8,
             "frame_size": "448x252", "audio": "16 kHz mono, first 30 s",
             "decoding": "next-token letter probabilities, temperature 0", "solved_rule": SOLVED_RULE,
             "source": "src/probing/items.py"},
            {"items": df, "by_group": by}, summary, files,
            f"Modality probes on {family}: text-only, vision-only, audio-only and audio+video models.")


def csv_tables(folder: Path, name: str, notes: str, config: dict) -> None:
    files = sorted(folder.glob("*.csv"))
    log_run(name, "analysis", config, {f.stem: pd.read_csv(f) for f in files}, {"n_tables": len(files)}, files, notes)


def phase_a() -> None:
    csv_tables(data_root() / "analysis" / "phaseA", "phaseA-baselines",
               "Text and class-label shortcut baselines (AVQA), event alignment (AVE), audio-visual signal (VGGSound).",
               {"source": "src/analysis/dataset_stats.py, src/analysis/av_relations.py"})


def phase_b() -> None:
    csv_tables(data_root() / "analysis" / "phaseB", "phaseB-embeddings",
               "Embedding modality probes: CLIP vision, CLAP audio, ImageBind audio/vision on AVQA, AVE, VGGSound.",
               {"clip": "openai/clip-vit-large-patch14", "clap": "laion/larger_clap_general",
                "imagebind": "imagebind_huge", "source": "src/analysis/embeddings.py, src/analysis/phase_b.py"})


def shortcut_filter() -> None:
    folder = data_root() / "analysis" / "filter"
    labels = folder / "avqa_val_item_labels.csv"
    df = pd.read_csv(labels)
    others = sorted(f for f in folder.glob("*.csv") if f != labels)
    summary = {"n_items": len(df), **{f"label/{k}": int(v) for k, v in df["label"].value_counts().items()}}
    log_run("avqa-shortcut-filter", "analysis",
            {"solved_rule": SOLVED_RULE, "label_priority": "text > vision > audio > needs-both > unresolved",
             "source": "src/analysis/shortcut_filter.py"},
            {"items": df, **{f.stem: pd.read_csv(f) for f in others}}, summary, [labels, *others],
            "Per-item shortcut label for AVQA val from all text, vision and audio probes.")


def hard_judge() -> None:
    p = data_root() / "hardset" / "judge.csv"
    df = pd.read_csv(p)
    summary = {"n_items": len(df),
               **{f"solved/{c}": round(float((df[f"{c}_n_correct"] >= 3).mean()), 4)
                  for c in ["none", "visual", "audio", "both"]}}
    log_run("avqa-hard-judge", "analysis",
            {"describer": MODEL, "judge": "Qwen/Qwen3-30B-A3B-Instruct-2507",
             "inputs": "no / visual-only / audio-only / both descriptions", "solved_rule": SOLVED_RULE,
             "source": "src/hardset/describe.py, src/hardset/judge.py, src/hardset/analyze.py"},
            {"items": df}, summary, [p], "Text judge answering AVQA val from per-modality descriptions.")


def avhbench() -> None:
    d = dataset_dir("avhbench")
    df = pd.read_csv(d / "probe.csv")
    with open(d / "probe_summary.json") as f:
        s = json.load(f)
    summary = {}
    for task, r in s.items():
        for c in CONDITIONS:
            summary.update({f"{task}/{c}/{m}": r[c][m] for m in ["acc", "yes_rate", "auc"]})
        summary[f"{task}/needs_both"] = r["needs_both"]
    log_run("avhbench-probe", "benchmark-probe",
            {"model": MODEL, "n_frames": yesno.N_FRAMES, "frame_size": "448x252", "seed": yesno.SEED,
             "audio": f"16 kHz mono, first {yesno.MAX_AUDIO_S:.0f} s",
             "answer": "p_yes from next-token yes/no probabilities, threshold 0.5",
             "tasks": "Audio-driven Video Hallucination, Video-driven Audio Hallucination, AV Matching",
             "source": "src/probing/yesno.py", "benchmark": "https://github.com/kaist-ami/AVHBench"},
            {"items": df}, summary, [d / "probe.csv", d / "probe_summary.json"],
            "AVHBench yes/no tasks under question-only, frames-only, audio-only and full-video inputs.")


def mcq_run(name: str, url: str, subset: str) -> None:
    d = dataset_dir(name)
    df = pd.read_csv(d / "probe.csv")
    for c in CONDITIONS:
        df[f"solved.{c}"] = [solved(n, k) for n, k in zip(df[f"{c}_n_correct"], df["k"])]
        df[f"accuracy.{c}"] = df[f"{c}_n_correct"] / df["k"]
    with open(d / "probe_summary.json") as f:
        s = json.load(f)
    summary = {}
    for t, r in s.items():
        summary.update({f"{t}/solved/{c}": v for c, v in r["solved"].items()})
        summary.update({f"{t}/accuracy/{c}": v for c, v in r["accuracy"].items()})
        summary.update({f"{t}/{k}": r[k] for k in ["n", "pass_blind", "needs_both"]})
    by_type = pd.DataFrame([{"type": t, "n": r["n"], **{f"solved.{c}": v for c, v in r["solved"].items()},
                             **{f"accuracy.{c}": v for c, v in r["accuracy"].items()},
                             "pass_blind": r["pass_blind"], "needs_both": r["needs_both"]} for t, r in s.items()])
    log_run(f"{name}-probe", "benchmark-probe",
            {"model": MODEL, "n_frames": mcq.N_FRAMES, "frame_size": "448x252", "seed": mcq.SEED,
             "audio": f"16 kHz mono, full clip up to {mcq.MAX_AUDIO_S:.0f} s", "solved_rule": SOLVED_RULE,
             "subset": subset, "source": "src/probing/mcq.py", "benchmark": url},
            {"items": df, "by_type": by_type}, summary, [d / "probe.csv", d / "probe_summary.json"],
            f"{name} multiple-choice questions under question-only, frames-only, audio-only and full-video inputs.")


RUNS = {
    **{f"probe-{f}": (lambda f=f: probe_family(f)) for f in FAMILY_GROUPS},
    "phaseA-baselines": phase_a, "phaseB-embeddings": phase_b, "avqa-shortcut-filter": shortcut_filter,
    "avqa-hard-judge": hard_judge,
    "avhbench-probe": avhbench,
    "dailyomni-probe": lambda: mcq_run("dailyomni", "https://huggingface.co/datasets/liarliar/Daily-Omni", "all"),
    "worldsense-probe": lambda: mcq_run("worldsense", "https://huggingface.co/datasets/honglyhly/WorldSense",
                                        "videos <= 2 min"),
}

if __name__ == "__main__":
    for n in sys.argv[1:]:
        RUNS[n]()
