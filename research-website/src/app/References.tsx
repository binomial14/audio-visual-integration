const groups = [
  {
    title: "Evaluation Benchmarks",
    items: [
      ["DAVE: Diagnostic Benchmark for Audio-Visual Evaluation", "https://arxiv.org/abs/2503.09321"],
      ["Daily-Omni: Audio-Visual Reasoning with Temporal Alignment", "https://arxiv.org/abs/2505.17862"],
      ["WorldSense: Evaluating Real-world Omnimodal Understanding", "https://arxiv.org/abs/2502.04326"],
      ["AV-Odyssey Bench", "https://arxiv.org/abs/2412.02611"],
      ["AVHBench: Cross-Modal Hallucination Benchmark", "https://arxiv.org/abs/2410.18325"],
      ["EPIC-KITCHENS Dataset", "https://epic-kitchens.github.io/"],
      ["AV-SpeakerBench: See, Hear, and Understand", "https://arxiv.org/abs/2512.02231"]
    ]
  },
  {
    title: "Training Datasets & Annotations",
    items: [
      ["LLP: Unified Multisensory Perception", "https://doi.org/10.1007/978-3-030-58580-8_26"],
      ["UnAV-100: Dense-Localizing Audio-Visual Events", "https://arxiv.org/abs/2303.12930"],
      ["VGGSounder: Audio-Visual Evaluations for Foundation Models", "https://openaccess.thecvf.com/content/ICCV2025/html/Zverev_VGGSounder_Audio-Visual_Evaluations_for_Foundation_Models_ICCV_2025_paper.html"],
      ["AVA-ActiveSpeaker", "https://doi.org/10.1109/ICASSP40776.2020.9053900"],
      ["Urban Sound & Sight", "https://doi.org/10.1109/ICASSP43922.2022.9747644"],
      ["AVSBench: Audio-Visual Segmentation", "https://doi.org/10.1007/978-3-031-19836-6_22"]
    ]
  },
  {
    title: "Models & Training Methods",
    items: [
      ["Qwen2.5-Omni Technical Report", "https://arxiv.org/abs/2503.20215"],
      ["Qwen3-Omni Technical Report", "https://arxiv.org/abs/2509.17765"],
      ["LoRA: Low-Rank Adaptation of Large Language Models", "https://arxiv.org/abs/2106.09685"],
      ["DeepSeek-VL2-Tiny Model", "https://huggingface.co/deepseek-ai/deepseek-vl2-tiny"],
      ["Qwen3-VL-4B-Instruct Model", "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct"]
    ]
  },
  {
    title: "Related Research",
    items: [
      ["OmniVideo-100K", "https://arxiv.org/abs/2606.14702"],
      ["AGQA: Compositional Spatio-Temporal Reasoning", "https://arxiv.org/abs/2103.16002"],
      ["CLEVR: A Diagnostic Dataset for Compositional Language and Visual Reasoning", "https://arxiv.org/abs/1612.06890"],
      ["Who Says What: Symbolic Trimodal Binding Mechanisms", "https://arxiv.org/abs/2609.31193"],
      ["Do Modern Video-LLMs Need to Listen?", "https://arxiv.org/abs/2509.17901"],
      ["AVATAR: Reinforcement Learning to See, Hear, and Reason over Video", "https://arxiv.org/abs/2508.03100"],
      ["OmniVideoBench", "https://arxiv.org/abs/2510.10689"],
      ["Do Audio-Visual Large Language Models Really See and Hear?", "https://arxiv.org/abs/2604.02605"],
      ["Predicting Sight and Sound for Audio-Visual Perception", "https://arxiv.org/abs/2611.37579"],
      ["When Vision Speaks for Sound", "https://arxiv.org/abs/2605.16403"],
      ["Large Language Models Are Not Robust Multiple Choice Selectors", "https://arxiv.org/abs/2309.03882"]
    ]
  }
];

export default function References() {
  return (
    <section
      id="references"
      className="scroll-mt-24 border-t border-zinc-800 bg-zinc-950 px-6 py-20 text-white"
    >
      <div className="mx-auto max-w-7xl">

        <h2 className="text-4xl font-bold tracking-tight">
          References & Resources
        </h2>

        <p className="mt-4 max-w-3xl text-zinc-400">
          Research papers, datasets, benchmark resources, and
          foundation models used in or related to this project.
        </p>

        <div className="mt-10 grid gap-10 md:grid-cols-2">
          {groups.map(group => (
            <div key={group.title}>

              <h3 className="mb-5 text-xl font-semibold text-violet-400">
                {group.title}
              </h3>

              <ul className="space-y-3">
                {group.items.map(([title, url]) => (
                  <li key={url}>
                    <a
                      href={url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="group flex items-start justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-4 text-sm text-zinc-300 transition hover:border-violet-500 hover:text-white"
                    >
                      <span>{title}</span>
                      <span className="text-violet-400">View</span>
                    </a>
                  </li>
                ))}
              </ul>

            </div>
          ))}
        </div>

        <div className="mt-12 rounded-2xl border border-zinc-800 p-6">

          <h3 className="text-lg font-semibold">
            Data Attribution
          </h3>

          <p className="mt-3 text-sm leading-relaxed text-zinc-400">
            EPIC-KITCHENS media examples are credited to the
            EPIC-KITCHENS research team. Short excerpts are
            presented for educational research demonstration.
          </p>

          <div className="mt-3 flex flex-wrap gap-4 text-sm text-violet-400">

            <a
              href="https://epic-kitchens.github.io/"
              target="_blank"
              rel="noopener noreferrer"
            >
              Dataset Source
            </a>

            <a
              href="https://creativecommons.org/licenses/by-nc/4.0/"
              target="_blank"
              rel="noopener noreferrer"
            >
              CC BY-NC 4.0
            </a>

          </div>

        </div>

        <div className="mt-12 border-t border-zinc-800 pt-8">

          <p className="font-semibold">
            Liang-Yuan Wu, Jason Chen, Shao-Fu Cheng, Jerry Lu
          </p>

          <p className="mt-2 text-sm text-zinc-400">
            New York University | CSCI-GA 2271 Computer Vision
            | Fall 2026
          </p>

          <a
            href="https://github.com/binomial14/cv_final"
            target="_blank"
            rel="noopener noreferrer"
            className="mt-5 inline-block rounded-xl border border-zinc-700 px-5 py-3 text-sm hover:border-violet-500"
          >
            View Project on GitHub
          </a>

        </div>

      </div>
    </section>
  );
}
