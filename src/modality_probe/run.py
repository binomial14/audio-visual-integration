"""Run the modality probe: every item under settings t / a / v / av and a set of option orders, greedy generation.

Usage (inside the four-ball handoff container, see trials/modality_probe/probe.sbatch):
  python3 -I src/modality_probe/run.py --model qwen25 --benches fourball,dave,dailyomni --limit 10 \
      --output_dir <dir> [--orders all|cyclic|random:N] [--max-new 12] [--check-noreuse 2]

Paths come from the command line or the environment: --data-root ($AV_DATA_ROOT; dave/ and dailyomni/ below it),
--fourball-dir ($FOURBALL_DIR, the handoff's dataset/ folder), --packages ($OMNI_PACKAGES, a site dir added before
importing torch / transformers).

Output in <output_dir>/<bench>/:
  items.jsonl      the selected items (with ffprobe duration); dropped.jsonl: items dropped and why
                   (items_p<i>of<N>.jsonl / dropped_p<i>of<N>.jsonl per array part with --part / --nparts)
  rows_<tag>.jsonl one row per (item, setting, order): generated text, parsed answer, correctness, first-step letter
                   probabilities, token counts and the group's timings (summarize.py reads these)
<output_dir>/config.json: the resolved configuration.
Rows are written per (item, setting) group and finished groups are skipped on restart, so a preempted job resumes.
Selection: --limit N items drawn with random.Random(--sample-seed) among those whose clip passes items.probe_media
(clips are probed in the drawn order until N pass), or --ids-file (one "<bench> <id>" per line).
--check-noreuse N: afterwards, run the first N items of each benchmark again with the cyclic orders and no media reuse
(each order a full prompt), to compare outputs and time against the reuse path."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import site
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from modality_probe import items as items_mod  # noqa: E402
from modality_probe.orders import orders_for, yn_orders  # noqa: E402
from modality_probe.parse import parse_mc, parse_yn  # noqa: E402
from modality_probe.prompts import SETTINGS, YN_FORMS, user_text  # noqa: E402

LETTERS = "ABCDEFGH"


def load_items(bench: str, args) -> tuple[list[dict], list[dict]]:
    if bench in ("fourball", "fourball_w2"):
        allit = items_mod.CONVERTERS[bench](Path(args.fourball_dir))
    else:
        allit = items_mod.CONVERTERS[bench](Path(args.data_root) / bench)
    ids = None
    if args.ids_file:
        ids = [ln.split(None, 1)[1].strip() for ln in Path(args.ids_file).read_text().splitlines()
               if ln.strip() and ln.split(None, 1)[0] == bench]
    if ids:
        pool = items_mod.select(allit, ids, 0, 0)
    elif args.limit:
        pool = list(allit)
        random.Random(args.sample_seed).shuffle(pool)
    else:  # full run: this array part's items only (sorted by id, every nparts-th)
        pool = sorted(allit, key=lambda it: it["id"])[args.part::args.nparts]
    kept, dropped = [], []
    infos = {}
    if not args.limit:  # probe the part's clips on threads (ffprobe is I/O bound)
        with ThreadPoolExecutor(8) as ex:
            infos = dict(zip(range(len(pool)), ex.map(items_mod.probe_item, pool)))
    for j, it in enumerate(pool):
        if args.limit and not ids and len(kept) >= args.limit:
            break
        info = infos.get(j) or items_mod.probe_item(it)
        if not info["ok"]:
            dropped.append({"id": it["id"], **info})
        elif args.max_dur and info["dur"] > args.max_dur:
            dropped.append({"id": it["id"], "ok": False, "reason": f"longer than {args.max_dur} s", "dur": info["dur"]})
        else:
            kept.append({**it, "dur": info["dur"]})
    return sorted(kept, key=lambda it: it["id"]), dropped


def resolve_adapter(spec: str) -> str:
    """--adapter value -> adapter dir. pick:<dirA>|<dirB>:<step> or pick:<dirA>+<dirB>:<step> (two copies of one
    training run): the copy whose final checkpoint ckpt/step_2837 was written first (else the first with
    ckpt/step_<step>), its ckpt/step_<step>."""
    if not spec.startswith("pick:"):
        return spec
    dirs, step = spec[5:].rsplit(":", 1)
    cands = [Path(d) for d in re.split(r"[|+]", dirs)]  # "+" for command lines that pass through a shell
    done = sorted((c / "ckpt" / "step_2837").stat().st_mtime for c in cands if (c / "ckpt" / "step_2837").is_dir())
    for c in sorted(cands, key=lambda c: (c / "ckpt" / "step_2837").stat().st_mtime
                    if (c / "ckpt" / "step_2837").is_dir() else float("inf")):
        if (c / "ckpt" / f"step_{step}").is_dir():
            return str(c / "ckpt" / f"step_{step}")
    raise SystemExit(f"no checkpoint step_{step} in {dirs} (finished copies: {len(done)})")


def decode_media(it: dict) -> dict:
    """Frames (T, C, H, W uint8) and the audio over the clip's span (media.decode_timed, frames at interval starts).
    The same frames serve v and av, the same waveform a and av."""
    import numpy as np
    import torch
    from modality_probe.media import SR, decode_timed, frame_count

    t0 = time.monotonic()
    fr = it["frames"]
    n = frame_count(it["dur"], fr["fps"], 2) if "fps" in fr else fr["n"]
    frames, _, audio, dur, fps = decode_timed(it["media"], n, it["dur"] + 1.0, "start")
    if it.get("audio_files"):  # separate audio files (not the video's own track): decoded whole, each on its own
        from modality_probe.media import decode_audio
        audios = [np.asarray(decode_audio(f, 7200.0), dtype=np.float32) for f in it["audio_files"]]
        return {"video": torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).contiguous(),
                "audio": None, "audios": audios, "vfps": float(fps),
                "meta": {"frames": int(frames.shape[0]), "audio_s": [round(len(a) / SR, 3) for a in audios],
                         "rms": [round(float(np.sqrt(np.mean(a.astype(np.float64) ** 2))), 5) for a in audios],
                         "t_decode": round(time.monotonic() - t0, 3)}}
    audio = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if len(audio) else 0.0
    return {"video": torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).contiguous(), "audio": audio,
            "vfps": float(fps), "meta": {"frames": int(frames.shape[0]), "audio_s": round(len(audio) / SR, 3),
                                         "rms": round(rms, 5), "t_decode": round(time.monotonic() - t0, 3)}}


def read_done(folder: Path) -> set[tuple]:
    done = set()
    for f in sorted(folder.glob("rows_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line cut by a kill
                continue
            if r.get("order_idx") == r.get("n_orders", 0) - 1:  # groups are written whole; last row marks done
                done.add((r["model"], r["item_id"], r["setting"], r["mode"]))
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["qwen25", "qwen3"])
    ap.add_argument("--benches", required=True, help=f"comma-separated, from {sorted(items_mod.CONVERTERS)}")
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--orders", default="all", help="all | cyclic | random:N | yn:<forms> (yes/no only)")
    ap.add_argument("--order-seed", type=int, default=0, help="seed for --orders random:N")
    ap.add_argument("--limit", type=int, default=0, help="items per benchmark (0 = all)")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--ids-file", type=Path)
    ap.add_argument("--max-dur", type=float, default=120.5, help="drop clips longer than this (s); 0 = no limit")
    ap.add_argument("--max-new", type=int, default=12, help="greedy generation length cap (tokens)")
    ap.add_argument("--order-batch", type=int, default=24, help="orders decoded together on one shared prefix")
    ap.add_argument("--no-reuse", action="store_true", help="run every order with its full prompt and media")
    ap.add_argument("--check-noreuse", type=int, default=0, help="items per benchmark rerun without reuse (cyclic)")
    ap.add_argument("--verify-tokens", action="store_true", help="check prefix + suffix ids against full prompts")
    ap.add_argument("--audio-max-s", type=float, default=0.0,
                    help="cut the audio to this many seconds (0 = the whole clip; the processors' own 30 s / 300 s "
                         "truncation is always off, see qwen_omni_hf.py)")
    ap.add_argument("--adapter", default="", help="LoRA adapter dir for the thinker (peft), or "
                    "pick:<dirA>|<dirB>:<step> = <dir>/ckpt/step_<step> of the run whose final checkpoint is oldest")
    ap.add_argument("--answer-prefix", default="", help="teacher-forced start of the assistant turn, e.g. 'Answer:' "
                    "(direct answers from models trained to write a chain first)")
    ap.add_argument("--tag", default="", help="model label in rows and logs (default: --model)")
    ap.add_argument("--pydeps", default=os.environ.get("SFT_PYDEPS"), help="site dir with peft (for --adapter)")
    ap.add_argument("--device-map", choices=["gpu", "auto"], default="gpu")
    ap.add_argument("--part", type=int, default=0, help="array task: items[part::nparts] (full runs, no --limit)")
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--data-root", default=os.environ.get("AV_DATA_ROOT"))
    ap.add_argument("--fourball-dir", default=os.environ.get("FOURBALL_DIR"))
    ap.add_argument("--packages", default=os.environ.get("OMNI_PACKAGES"))
    args = ap.parse_args()
    benches = [b for b in args.benches.split(",") if b]
    settings = [s for s in args.settings.split(",") if s]
    assert set(settings) <= set(SETTINGS) and all(b in items_mod.CONVERTERS for b in benches), (settings, benches)
    if args.pydeps:
        site.addsitedir(args.pydeps)
    if args.packages:
        site.addsitedir(args.packages)
        sys.path[:] = [args.packages] + [p for p in sys.path if p != args.packages]

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    work = {}
    for b in benches:
        its, dropped = load_items(b, args)
        (out / b).mkdir(exist_ok=True)
        if args.shard == 0:
            sfx = "" if args.nparts == 1 else f"_p{args.part}of{args.nparts}"
            (out / b / f"items{sfx}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in its))
            (out / b / f"dropped{sfx}.jsonl").write_text("".join(json.dumps(d) + "\n" for d in dropped))
        print(f"{b}: {len(its)} items, {len(dropped)} dropped {[d['reason'] for d in dropped]}", flush=True)
        work[b] = its[args.shard::args.nshards]

    from modality_probe.qwen_omni_hf import QwenOmniHF
    t0 = time.monotonic()
    adapter = resolve_adapter(args.adapter)
    tag = args.tag or args.model
    be = QwenOmniHF(args.model, args.device_map, audio_max_s=args.audio_max_s, adapter=adapter,
                    answer_prefix=args.answer_prefix)
    import torch
    gpu = torch.cuda.get_device_name(0)
    print(f"loaded {be.model_id}@{be.revision[:8]} in {time.monotonic() - t0:.0f}s on {gpu}", flush=True)
    if args.shard == 0 and args.part == 0:
        cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "model_id": be.model_id,
               "revision": be.revision, **be.versions, "gpu": gpu, "decoding": "greedy",
               "adapter_resolved": adapter, "tag": tag,
               "letter_p": 'softmax over the vocabulary at the first answer step; p("X") + p(" X"), renormalised over '
                           "the k letters (diagnostic)",
               "media": "av interleaved (use_audio_in_video); v same frames no audio; a same audio no frames; t none"}
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    ftag = (f"{tag}_p{args.part}of{args.nparts}_s{args.shard}of{args.nshards}_"
           f"{os.environ.get('SLURM_JOB_ID', 'local')}_{os.environ.get('SLURM_RESTART_COUNT', '0')}")
    rng = random.Random(args.order_seed)
    passes = [(args.orders, not args.no_reuse, None)]
    if args.check_noreuse:
        passes.append(("cyclic", False, args.check_noreuse))
    pool = ThreadPoolExecutor(2)
    for order_spec, reuse, first_n in passes:
        mode = f"{order_spec}|{'reuse' if reuse else 'noreuse'}"
        for b in benches:
            folder = out / b
            done = read_done(folder)
            its = work[b] if first_n is None else work[b][:first_n]
            todo = [i for i in its if any((tag, i["id"], s, mode) not in done for s in settings)]
            print(f"[{mode}] {b}: {len(todo)} of {len(its)} items to do", flush=True)
            fh = (folder / f"rows_{ftag}.jsonl").open("a")
            futs = {}  # decode the next two clips on CPU threads while the GPU works
            for j, it in enumerate(todo):
                for jj in range(j, min(j + 3, len(todo))):
                    if jj not in futs:
                        futs[jj] = pool.submit(decode_media, todo[jj])
                try:
                    media = futs.pop(j).result()
                except Exception as e:  # noqa: BLE001  undecodable clip: log and move on
                    print(f"DECODE_FAIL {b} {it['id']}: {e!r}", flush=True)
                    continue
                k = len(it["options"]) if it["fmt"] == "mc" else 0  # 0: yes / no
                orders = (orders_for(order_spec, k, it["n_fixed"], rng) if it["fmt"] == "mc"
                          else yn_orders(order_spec, len(YN_FORMS)))
                for s in settings:
                    if (tag, it["id"], s, mode) in done:
                        continue
                    texts = [user_text(it, s, o) for o in orders]
                    try:
                        res, grp = be.run_group(texts, s, None if s == "t" else media, k, args.max_new, reuse,
                                                args.order_batch, args.verify_tokens)
                    except (ValueError, torch.OutOfMemoryError) as e:  # too long for the context, or OOM: log, go on
                        torch.cuda.empty_cache()
                        fail = {"model": tag, "bench": b, "item_id": it["id"], "setting": s, "mode": mode,
                                "dur": it["dur"], "error": f"{type(e).__name__}: {str(e)[:300]}",
                                "job": os.environ.get("SLURM_JOB_ID")}
                        with open(folder / "failures.jsonl", "a") as ff:
                            ff.write(json.dumps(fail) + "\n")
                        print(f"GROUP_FAIL {b} {it['id']} {s} dur {it['dur']:.0f}s: {fail['error']}", flush=True)
                        continue
                    rows = []
                    for oi, (o, r) in enumerate(zip(orders, res)):
                        if it["fmt"] == "mc":
                            shown = [it["options"][x] for x in o]
                            slot = parse_mc(r["gen"], shown)
                            picked = o[slot] if slot is not None else None
                            correct = picked == it["gold"]
                            gold_slot = list(o).index(it["gold"])
                        else:
                            picked = parse_yn(r["gen"])
                            slot, correct, gold_slot = picked, picked == it["gold"], None
                        row = {"model": tag, "adapter": adapter, "bench": b, "item_id": it["id"],
                               "task_type": it["task_type"], "cluster": it.get("cluster"),
                               "setting": s, "mode": mode, "order_spec": order_spec, "reuse": reuse,
                               "order_idx": oi, "n_orders": len(orders), "order": list(o), "k": k,
                               "n_fixed": it["n_fixed"], "gold": it["gold"], "gold_slot": gold_slot,
                               "parsed_slot": slot, "picked": picked, "correct": bool(correct), **r,
                               **{key: v for key, v in grp.items() if key != "rendered0"},
                               "t_decode": media["meta"]["t_decode"], "media_meta": media["meta"], "dur": it["dur"],
                               "host": socket.gethostname(), "gpu": gpu, "job": os.environ.get("SLURM_JOB_ID")}
                        if oi == 0:
                            row["user_text"], row["prompt"] = texts[0], grp["rendered0"]
                        rows.append(row)
                    fh.write("".join(json.dumps(x) + "\n" for x in rows))
                    fh.flush()
                    os.fsync(fh.fileno())
                    acc = sum(x["correct"] for x in rows) / len(rows)
                    print(f"{b} {it['id']} {s}: acc {acc:.2f} parsed {sum(x['parsed_slot'] is not None for x in rows)}"
                          f"/{len(rows)} tok {grp['n_tok']} aud {grp['n_aud']} ({grp['audio_s_used']}s of "
                          f"{it['dur']:.0f}s) vid {grp['n_vid']} ob {grp.get('order_batch_used')} "
                          f"t {grp['t_proc'] + grp['t_prefill'] + grp['t_orders']:.1f}s mem {grp['mem_peak_gb']}GB "
                          f"gen0 {res[0]['gen']!r}", flush=True)
            fh.close()
    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
