# Provenance and external dependencies

The Python orchestration, C# procedural scene/actor code, scripts, and handoff
prose were developed for this project with AI assistance. They are not copied
from a robotics paper or external renderer repository. Generated Unity scenes,
meshes, and materials come from the included procedural factories; this source
contribution includes no Asset Store models, downloaded datasets, pretrained
weights, or external audio.

This file records dependency provenance; it does not grant a new license for
the team's own code. The project maintainers choose that license separately.

| Component | Use / upstream reference | Included here? |
|---|---|---|
| Unity | Editor/Player APIs; [software terms](https://unity.com/legal/editor-terms-of-service/software) | Project code/settings only; no Editor, Player binaries, license files, or proprietary shader source |
| Pillow | Preview composition; [upstream license](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | Dependency declaration only |
| FFmpeg | Encoding and decode verification; [license information](https://ffmpeg.org/legal.html) | Command invocations/install recipe only; no binaries or vendored implementation |
| Mesa | Software Vulkan; [license information](https://docs.mesa3d.org/license.html) | Install recipe only |
| SingularityCE | Runtime container execution/conversion; [upstream license](https://github.com/sylabs/singularity/blob/main/LICENSE.md) | Commands and a publisher-checksummed package recipe; no vendored package |
| PRoot | Legacy installer regression helper; [upstream COPYING](https://github.com/proot-me/proot/blob/master/COPYING) | Original downloader helper only; no PRoot source/binary; unused by offline setup |
| JSON Schema | Optional authoring validation; [jsonschema license](https://github.com/python-jsonschema/jsonschema/blob/main/COPYING) | Original schema and optional development install instruction only |

Using a tool as an external dependency is distinct from copying its source into
this repository. Preserve upstream notices/licenses when building a separate
runtime artifact; check the actual package/build licenses before redistributing
that artifact. This branch publishes no third-party binaries. Any future copied
implementation must include an inline source/license attribution and follow the
repository's approval rule for unclear or copyleft reuse.

The course handout and historical run logs are retained by the owner outside
Git. Relevant course settings are summarized in
[hpc/COURSE_SETTINGS.md](hpc/COURSE_SETTINGS.md).
