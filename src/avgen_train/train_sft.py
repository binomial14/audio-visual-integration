"""Supervised fine-tuning of the Qwen2.5-Omni-7B thinker on avgen items (LoRA), one recipe for every input setting.

Recipe (plan-finetune-v3b-2026-12-17, user decisions): LoRA r 16, alpha 32, dropout 0.05 on the thinker language
model's attention (q/k/v/o) and MLP (gate/up/down) projections; audio / vision encoders and projectors frozen; AdamW
lr 1e-4, no weight decay, linear warmup 20 steps then cosine decay to 0; 8 examples per optimizer step (batch 1 x
grad-accum 8); bf16; gradient checkpointing; grad-norm clip 1.0. Loss = cross-entropy on the target tokens (the chain,
data.target, plus <|im_end|>), every target token weighted equally: per-example token losses are summed and the
gradients divided by the number of target tokens in the optimizer step. Prompt and media tokens carry no loss.

Model, processor, prompt rendering and media layout are those of the modality probe (modality_probe/qwen_omni_hf.py,
full audio, no truncation); the input setting is --input-streams (av / a / v / none) or each item's input_streams.

Examples: an epoch is --num-examples examples (default: the number of items), drawn as seeded shuffled passes over the
items (a smaller pool is repeated, so every model gets the same number of examples and steps); steps per epoch =
num_examples / accum. The LR schedule spans --schedule-epochs (default 1, the plan's recipe: warmup, then cosine to 0
at the end of the epoch). To keep the option of a 2nd epoch, start with --schedule-epochs 2 --epochs 1: the run stops
halfway down the 2-epoch cosine (LR at ~50% of the peak), and rerunning with --epochs 2 and the same output dir resumes
from its last checkpoint with the same example order and schedule, equal to a straight 2-epoch run. A run started with
--schedule-epochs 1 cannot be extended this way (its LR is already 0; resuming with another horizon is refused).
Checkpoints: adapters every 25% of an epoch (ckpt/step_<n>, with train_state.json), and ckpt/last (adapter + optimizer +
scheduler + step, in two alternating slots ckpt/last_a, ckpt/last_b named by ckpt/last.txt) every --save-every steps
for resuming (preemptible jobs: rerun the same command). loss.csv per
optimizer step; W&B project av-integration, group avgen-sft.

Adapted from trials/annot_reason/train.py (this project's own code, which trained the train_v2 adapters): same LoRA
targets and resume scheme; changed: avgen reader, per-token loss, cosine schedule, probe media pipeline.

Usage (inside the four-ball handoff container, see trials/avgen_sft/sft.sbatch):
  python3 -I src/avgen_train/train_sft.py --items <items.jsonl> --output_dir <dir> [--input-streams av|a|v|none]
      [--seed 0] [--num-examples N] [--epochs 1] [--schedule-epochs 2] [--max-steps N] [--limit N]"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import site
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from avgen_train import data  # noqa: E402

TARGETS = r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def checkpoints(steps_per_epoch: int, epochs: float) -> list[int]:
    """Steps at every 25% of an epoch up to `epochs` epochs (distinct, >= 1)."""
    n = math.ceil(4 * epochs - 1e-9)
    return sorted({max(1, round(steps_per_epoch * k / 4)) for k in range(1, n + 1)})


def lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warmup over `warmup` steps, then cosine from 1 to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def step_ends(e: int, accum: int, n_order: int) -> bool:
    """True if example e closes an optimizer step: every accum examples, and the last (possibly partial) window."""
    return (e + 1) % accum == 0 or e + 1 == n_order


def example_order(n_items: int, n_examples: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < n_examples:
        ep = list(range(n_items))
        rng.shuffle(ep)
        order += ep
    return order[:n_examples]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--input-streams", choices=sorted(data.SETTING), default=None,
                    help="override every item's input (default: the item's input_streams, else av)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-examples", type=int, default=0,
                    help="examples per epoch (0 = number of items; a smaller pool is repeated)")
    ap.add_argument("--epochs", type=float, default=1.0, help="train this many epochs (continue a run by raising it)")
    ap.add_argument("--schedule-epochs", type=float, default=1.0,
                    help="LR schedule horizon in epochs: warmup then cosine to 0 at this point; keep it fixed when "
                         "continuing a run, so epoch 2 is the same schedule as a straight 2-epoch run")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (smoke)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N items after a seeded shuffle (smoke)")
    ap.add_argument("--include-ids", default="", help="comma-separated item ids always included with --limit")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6, help="media-decoding DataLoader workers")
    ap.add_argument("--wandb", default="online")
    ap.add_argument("--packages", default=os.environ.get("OMNI_PACKAGES"))
    ap.add_argument("--pydeps", default=os.environ.get("SFT_PYDEPS"), help="site dir with peft")
    args = ap.parse_args()
    for d in (args.packages, args.pydeps):
        if d:
            site.addsitedir(d)
    if args.packages:
        sys.path[:] = [args.packages] + [p for p in sys.path if p != args.packages]
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    from modality_probe.qwen_omni_hf import QwenOmniHF

    out = args.output_dir
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    items = data.load(args.items, args.split)
    if args.limit:
        keep = set(x for x in args.include_ids.split(",") if x)
        rest = [it for it in items if it["id"] not in keep]
        random.Random(args.seed).shuffle(rest)
        items = [it for it in items if it["id"] in keep] + rest[: max(0, args.limit - len(keep))]
    n_ex = args.num_examples or len(items)  # per epoch
    spe = math.ceil(n_ex / args.accum)  # optimizer steps per epoch
    sched_total = math.ceil(args.schedule_epochs * spe)
    order = example_order(len(items), math.ceil(max(args.epochs, args.schedule_epochs) * n_ex), args.seed)
    total = math.ceil(args.epochs * spe)
    if args.max_steps:
        total = min(total, args.max_steps)
    if args.epochs > args.schedule_epochs:
        print(f"warning: --epochs {args.epochs} > --schedule-epochs {args.schedule_epochs}: LR is 0 after the horizon",
              flush=True)
    saves = checkpoints(spe, args.epochs)
    print(f"{len(items)} items, {n_ex} examples/epoch, {spe} steps/epoch, training to step {total}, LR horizon "
          f"{sched_total} steps, checkpoints at {saves}", flush=True)

    torch.manual_seed(args.seed)
    be = QwenOmniHF("qwen25", "gpu")
    model = be.model
    model.lm_head._forward_pre_hooks.clear()  # the probe keeps only the last position; training needs all
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    ptr = out / "ckpt" / "last.txt"  # names the newest complete resume slot (ckpt/last_a or ckpt/last_b)
    last = out / "ckpt" / ptr.read_text().strip() if ptr.exists() else out / "ckpt" / "none"
    if (last / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(last), is_trainable=True)
        print(f"resuming from {last}", flush=True)
    else:
        model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05,
                                                 target_modules=TARGETS))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, args.warmup, sched_total))
    step = 0
    if (last / "state.pt").exists():
        st = torch.load(last / "state.pt", map_location="cpu", weights_only=False)
        if st.get("sched_total", sched_total) != sched_total:
            raise SystemExit(f"LR horizon changed ({st['sched_total']} -> {sched_total} steps): keep "
                             "--schedule-epochs, --num-examples and --accum as in the original run")
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
    tok, dev = be.tok, be.device
    im_end = "<|im_end|>"

    class Media(torch.utils.data.Dataset):
        def __init__(self, idx: list[int]):
            self.idx = idx

        def __len__(self) -> int:
            return len(self.idx)

        def __getitem__(self, j: int):
            e = self.idx[j]
            it = items[order[e]]
            if data.setting_of(it, args.input_streams) == "t":
                return e, None, None
            try:
                return e, data.decode(it), None
            except Exception as ex_:  # noqa: BLE001  undecodable clip: skipped and logged
                return e, None, repr(ex_)[:120]

    import wandb
    name = f"{out.name}-{args.input_streams or 'item'}-s{args.seed}"
    run = wandb.init(project="av-integration", group="avgen-sft", name=name, mode=args.wandb, dir=str(out),
                     resume="allow", id=name[:60].replace("/", "-"),
                     config={**{k: str(v) for k, v in vars(args).items()}, "model": be.model_id,
                             "revision": be.revision, "n_items": len(items), "n_examples_per_epoch": n_ex,
                             "steps_per_epoch": spe, "lr_horizon_steps": sched_total, "train_to_step": total,
                             "checkpoints": saves, "lora_targets": TARGETS, "loss": "per-token CE on target",
                             "items_md5": hashlib.md5(open(args.items, "rb").read()).hexdigest()})
    lf = open(out / "loss.csv", "a")
    w = csv.writer(lf)
    if step == 0:
        w.writerow(["step", "loss", "n_tok", "n_ex", "skipped", "lr", "sec", "sec_step", "mem_gb", "max_len"])
    model.train()
    t0 = t_step = time.monotonic()
    win = {"loss": 0.0, "ntok": 0, "nex": 0, "skip": 0, "maxlen": 0}
    torch.cuda.reset_peak_memory_stats()
    loader = torch.utils.data.DataLoader(Media(list(range(step * args.accum, len(order)))), batch_size=None,
                                         shuffle=False, collate_fn=lambda x: x, num_workers=args.workers,
                                         prefetch_factor=4 if args.workers else None)
    for e, media, err in loader:
        if step >= total:
            break
        it = items[order[e]]
        setting = data.setting_of(it, args.input_streams)
        if err is not None:
            print("skip", it["id"], err, flush=True)
            win["skip"] += 1
        else:
            tgt = data.target(it) + im_end
            text = be.render(data.prompt(it, setting), setting) + tgt
            inp = be.process(text, setting, media)
            tgt_ids = tok.encode(tgt, add_special_tokens=False)
            n_t = len(tgt_ids)
            ids = inp["input_ids"].to(dev)
            if ids[0, -n_t:].tolist() != tgt_ids:
                raise RuntimeError(f"target tokens are not the tail of the prompt ids: {it['id']}")
            placed = {k: (v.to(dev, dtype=torch.bfloat16) if v.is_floating_point() else v.to(dev))
                      if torch.is_tensor(v) else v for k, v in inp.items()}
            outp = model(**placed, use_audio_in_video=setting == "av", use_cache=False)
            logits = outp.logits[0, -n_t - 1:-1].float()
            ce = torch.nn.functional.cross_entropy(logits, ids[0, -n_t:], reduction="sum")
            ce.backward()  # gradients divided by the step's target-token count below
            win["loss"] += float(ce)
            win["ntok"] += n_t
            win["nex"] += 1
            win["maxlen"] = max(win["maxlen"], int(ids.shape[1]))
            del outp, logits, ce
        # an optimizer step every accum examples, and one for the last (partial) window of the example order, so the
        # final step (= ceil(examples / accum)) and its checkpoint happen (22,694 / 8: the last step has 6 examples)
        if step_ends(e, args.accum, len(order)):
            if win["ntok"]:
                for p in params:
                    if p.grad is not None:
                        p.grad.div_(win["ntok"])
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            now = time.monotonic()
            row = [step, win["loss"] / max(1, win["ntok"]), win["ntok"], win["nex"], win["skip"],
                   sched.get_last_lr()[0], round(now - t0, 1), round(now - t_step, 2),
                   round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), win["maxlen"]]
            t_step = now
            w.writerow(row)
            lf.flush()
            run.log({"loss": row[1], "n_tok": row[2], "lr": row[5], "sec_step": row[7], "mem_gb": row[8]}, step=step)
            print(f"step {step}/{total} loss {row[1]:.4f} tok {row[2]} {row[7]:.1f}s/step mem {row[8]}GB "
                  f"maxlen {row[9]}", flush=True)
            win = {k: 0 for k in win}
            torch.cuda.reset_peak_memory_stats()
            if step in saves:
                d = out / "ckpt" / f"step_{step}"
                model.save_pretrained(str(d))
                (d / "train_state.json").write_text(json.dumps({"step": step, "epoch": round(step / spe, 4),
                                                                "lr": sched.get_last_lr()[0]}) + "\n")
            if step % args.save_every == 0 or step == total:
                # two alternating slots: the one not named in last.txt is overwritten, then last.txt points to it,
                # so a kill during saving leaves the previous resume point intact (nothing is deleted)
                slot = "last_b" if ptr.exists() and ptr.read_text().strip() == "last_a" else "last_a"
                model.save_pretrained(str(out / "ckpt" / slot))
                torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                            "sched_total": sched_total},
                           out / "ckpt" / slot / "state.pt")
                (out / "ckpt" / "last.tmp.txt").write_text(slot)
                (out / "ckpt" / "last.tmp.txt").replace(ptr)
    run.finish()
    print("TRAIN_DONE", step, flush=True)


if __name__ == "__main__":
    main()
