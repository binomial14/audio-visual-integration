#!/usr/bin/env python3
"""Build a local video gallery, labeled contact sheet, and synchronized overview."""
import argparse
import html
import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    clips = manifest["clips"]
    unity = manifest.get("engine") == "Unity"
    columns = min(5, len(clips))
    rows = math.ceil(len(clips) / columns)
    cell_w, cell_h, label_h = 320, 180, 54
    sheet = Image.new("RGB", (columns * cell_w, rows * (cell_h + label_h)), "#17202b")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    cards = []
    for i, clip in enumerate(clips):
        cid = clip["id"]
        image = Image.open(root / "thumbnails" / f"{cid}.png").convert("RGB").resize((cell_w, cell_h))
        x, y = (i % columns) * cell_w, (i // columns) * (cell_h + label_h)
        sheet.paste(image, (x, y))
        label = cid.replace("_", " ")
        # Wrap labels so long composite names fit the tile.
        words, lines, line = label.split(), [], ""
        for word in words:
            candidate = (line + " " + word).strip()
            if draw.textlength(candidate, font=font) > cell_w - 20 and line:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
        draw.multiline_text((x + 10, y + cell_h + 7), "\n".join(lines), font=font, fill="white", spacing=3)
        scene_path = html.escape(clip.get("scene", f"blends/{cid}.blend"), quote=True)
        scene_label = "Unity scene" if unity else "Blender scene"
        scene_link = f' · <a href="{scene_path}">{scene_label}</a>' if "scene" in clip or not unity else ""
        cards.append(f'''<article><h2>{html.escape(label)}</h2>
<video controls loop muted playsinline preload="metadata" poster="thumbnails/{cid}.png">
<source src="videos/{cid}.mp4" type="video/mp4"></video>
<p>{html.escape(clip['description'])}</p><footer>5.000 s · {clip['fps']} fps · {clip['frames']} frames
 · <a href="annotations/{cid}.json">Annotations</a> · <a href="trajectories/{cid}.jsonl">Trajectories</a>
 {scene_link}</footer></article>''')
    sheet.save(root / "contact_sheet.jpg", quality=94)
    page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Five-second synthetic animation pilot</title><style>
*{box-sizing:border-box}body{margin:0;background:#101923;color:#eef4f8;font:16px system-ui,sans-serif}
main{max-width:1300px;margin:auto;padding:32px}h1{font-size:30px;margin:0 0 8px}
.sub{color:#b9c8d8;line-height:1.65;margin-bottom:25px}button{background:#79d8bf;border:0;border-radius:7px;padding:10px 16px;margin-right:8px;cursor:pointer;font:inherit}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px;margin-top:24px}
article{background:#1c2a39;border:1px solid #344354;border-radius:12px;overflow:hidden}h2{font-size:17px;padding:14px 16px;margin:0}
video{display:block;width:100%;background:#d9dfe4}p{padding:0 16px;line-height:1.55}footer{color:#b9c8d8;padding:0 16px 18px;font-size:13px;line-height:1.8}
a{color:#96deff}</style><main><h1>Five-second synthetic animation pilot</h1>
<p class="sub">Blank indoor room · procedural 3D person, dog, and ball · silent video<br>
Speaking and barking are visible motions with timing cues for adding audio later. No text labels appear inside the clips.</p>
<button onclick="document.querySelectorAll('video').forEach(v=>{v.currentTime=0;v.play()})">Play all from start</button>
<button onclick="document.querySelectorAll('video').forEach(v=>v.pause())">Pause all</button>
<div class="grid">''' + "\n".join(cards) + '''</div></main></html>'''
    if unity:
        page = page.replace("Five-second synthetic animation pilot", "Unity five-second synthetic animation pilot")
    (root / "preview.html").write_text(page)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-filter_complex_threads", "4"]
    for clip in clips:
        command += ["-threads", "1", "-i", str(root / clip["video"])]
    filters = [f"[{i}:v]scale=320:180,setsar=1[v{i}]" for i in range(len(clips))]
    if len(clips) == 1:
        filters.append("[v0]null[grid]")
    else:
        layout = "|".join(f"{(i % columns) * 320}_{(i // columns) * 180}" for i in range(len(clips)))
        inputs = "".join(f"[v{i}]" for i in range(len(clips)))
        filters.append(f"{inputs}xstack=inputs={len(clips)}:layout={layout}:fill=black[grid]")
    command += ["-filter_complex", ";".join(filters), "-map", "[grid]", "-an", "-t", "5",
                "-c:v", "libx264", "-crf", "19", "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(root / "overview.mp4")]
    subprocess.run(command, check=True)
    print(f"Preview: {root / 'preview.html'}")


if __name__ == "__main__":
    main()
