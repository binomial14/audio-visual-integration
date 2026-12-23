"""Login-node CPU check for decomp.py: data, unit plan, prompts, input token counts per mode (no model weights).

Loads the 160 clips (sha256-checked), plans the units, decodes one clip with and without audio, builds the processor
inputs for conditions 1 / 2_A / 2_V / 4a and prints token counts, prints rendered 3a and 4a prompts, and asserts that
decomp.mcq equals the handoff bundle's mcq_protocol.prompt_text.
Usage (in an env with torch; the bundle's pinned packages are put first on sys.path):
  python -I src/fourball/cpu_check.py qwen25 [--handoff $FOURBALL_HANDOFF]
Original code of this project (2026-11-23 trial fourball_decomp); moved into the repo on 2026-12-22 with the paths taken
from arguments / the environment.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourball import decomp as D  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('model', choices=['qwen25', 'qwen3'])
ap.add_argument('--handoff', type=Path, default=os.environ.get('FOURBALL_HANDOFF'))
args = ap.parse_args()
if args.handoff is None:
    ap.error('--handoff or $FOURBALL_HANDOFF is required')
H = Path(args.handoff)
ad = D.handoff_adapter(H, args.model)
clips = D.load_clips(H / 'dataset', verify_sha=True)
units = D.plan_units(clips)
print('clips', len(clips), 'units', len(units), 'groups', sum(len(g) for _, _, g in units))
smoke = [c for c in clips if c['world'] == 'world_000' and c['video_id'][-1] == str(c['s'])]
print('smoke clips', [(c['id'], c['video_id'], c['audio_id'], c['s'], c['o'], c['y']) for c in smoke])
snap = D.model_snapshot(H, args.model)
from transformers import AutoProcessor  # noqa: E402
P = AutoProcessor.from_pretrained(snap['path'], local_files_only=True)


class R(D.Runner):
    def __init__(s):
        import torch
        s.torch = torch; s.adapter = ad; s.fps = 10; s.max_pixels = 100352; s.processor = P; s.tok = P.tokenizer
        s.aud_id = s.tok.convert_tokens_to_ids(P.audio_token); s.vid_id = s.tok.convert_tokens_to_ids(P.video_token)
        s.device = 'cpu'

        class M:
            dtype = torch.bfloat16
        s.model = M()


r = R()
print('audio/video tokens', P.audio_token, r.aud_id, P.video_token, r.vid_id)
c = smoke[1]
mav = r.decode(c['media'], True); mv = r.decode(c['media'], False)
print('av media', {k: mav[k] for k in ('video_sha', 'audio_sha', 'frames', 'frame_hw', 'audio_samples', 'vfps')})
print('v  media', {k: mv[k] for k in ('video_sha', 'audio_sha', 'frames', 'frame_hw', 'audio_samples', 'vfps')})
for cond, mode, txt in [('1', 'av', D.body(D.Q, D.COLORS)), ('2_A', 'a', D.mcq(D.QA, D.SLOTS)), ('2_V', 'v', D.mcq(D.QV.format('second'), D.COLORS)),
                        ('4a', 't', D.oracle_text(c['o'], c['s']) + '\n' + D.body(D.Q, D.COLORS))]:
    texts = [r.render(D.mcq(D.Q, D.rot(D.COLORS, k)) if cond == '1' else txt, mode) for k in range(4)]
    _, info = r.inputs(texts, mode, mav)
    print(cond, mode, info)
print('--- rendered 3a prompt ---'); print(r.render(D.body(D.Q, D.COLORS) + '\n' + D.DESC['3a'], 'av', prefix=D.tf_prefix('Landing order: red, blue\nSounds: beep\nAnswer: B')))
print('--- rendered 4a prompt ---'); print(r.render(D.oracle_text(c['o'], c['s']) + '\n' + D.body(D.Q, D.COLORS) + '\nReply with only one letter: A, B, C, or D.', 't'))
from src.evaluation.mcq_protocol import prompt_text  # noqa: E402  (the bundle's src package)
assert D.mcq(D.Q, D.COLORS) == prompt_text(D.Q, D.COLORS); print('mcq == handoff prompt_text: OK')
