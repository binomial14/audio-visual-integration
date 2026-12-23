# Supplementary audio-visual evaluation

Jason Chen | NYU Computer Vision

These are adapted HPC runners and aggregate results for the small-model experiments. The main report uses a separate consistency protocol. Paths are configurable and EPIC uses the archived runners directly instead of regenerating them from the AV scripts.

## Results

- metrics/av.csv covers 300 items each from AV-SpeakerBench and WorldSense in three formats across four configurations (7,200 responses).
- metrics/epic.csv covers 703 screened multiple-choice questions, 316 matching questions per format and 967 verification questions across four configurations (9,208 responses).
- Qwen2.5-Omni-3B uses frames, audio, or both. DeepSeek-VL2-Tiny uses frames only. Strict accuracy includes unparsed responses in the denominator. Qwen audio-only T4 had 789 unparsed outputs. Qwen returned the identity permutation for every matching task, so interpret these scores with caution.

## Running on Linux

Use absolute paths. AV_ROOT contains models/ and separate envs/qwen and envs/deepseek environments. Qwen needs Transformers 4.52.3, qwen-omni-utils and FFmpeg in envs/qwen/bin. DeepSeek needs deepseek_vl2. Both need CUDA PyTorch, OpenCV, Pillow and NumPy. Use trusted team exports. This snapshot omits media, weights, environments and raw responses.

Run from this directory with AV_ROOT and EPIC_ROOT set to separate writable working directories. AV_DATA and EPIC_DATA point to the respective source directories containing export/. EPIC_DATA must match the path prefix in the source metadata.

~~~bash
mkdir -p "$AV_ROOT/full/results"
python3 av/prepare_full.py
python3 av/extract_full_videos.py
python3 av/generate_full_tasks.py
for mode in av audio visual; do
  "$AV_ROOT/envs/qwen/bin/python" av/run_qwen_block_sdpa.py --mode "$mode" || break
done
env -u PYTORCH_CUDA_ALLOC_CONF "$AV_ROOT/envs/deepseek/bin/python" av/run_deepseek_full.py
~~~

EPIC requires the precomputed 703 T1 tasks at $EPIC_ROOT/full/data/full_tasks.jsonl and accessible clip paths. The upstream visual screening script is outside this snapshot. It excluded 173 of 876 items answered correctly in all three shuffled visual trials.

~~~bash
python3 epic/prepare_epic_all.py
bash epic/epic_auto.sh gpu1
bash epic/epic_auto.sh gpu2
~~~

The two groups can run sequentially or on separate allocated nodes. Use a fresh output directory for a changed protocol. Existing task IDs are used for resumption.
