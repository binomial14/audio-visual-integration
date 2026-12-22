"use client";

import { useState } from "react";

const datasets = [
  { name: "DAVE", total: 2425, query: 16.9, audio: 13.0, video: 35.9, partial: 57.6, remaining: 1029, unsolved: 80.6 },
  { name: "Daily-Omni", total: 1197, query: 37.8, audio: 30.2, video: 25.1, partial: 79.1, remaining: 250, unsolved: 83.6 },
  { name: "WorldSense", total: 3172, query: 24.7, audio: 27.9, video: 24.3, partial: 64.6, remaining: 1123, unsolved: 93.9 },
  { name: "AV-Odyssey", total: 620, query: 2.9, audio: 15.5, video: 16.1, partial: 28.4, remaining: 444, unsolved: 93.9 },
  { name: "AVHBench", total: 5302, query: 63.7, audio: 26.1, video: 25.6, partial: 96.2, remaining: 199, unsolved: 38.7 },
];

const views = [
  { id: "partial", label: "Any Partial Input", color: "#8b5cf6", description: "Questions solved using text, audio alone, or silent video." },
  { id: "query", label: "Text Only", color: "#64748b", description: "Questions solved using only the question and answer choices." },
  { id: "audio", label: "Audio Only", color: "#f59e0b", description: "Questions solved with audio input under the probing protocol." },
  { id: "video", label: "Visual Only", color: "#3b82f6", description: "Questions solved with silent video under the probing protocol." },
  { id: "unsolved", label: "Unsolved After Filtering", color: "#ef4444", description: "Percentage of retained questions that remain unsolved with both audio and video." },
] as const;

type View = typeof views[number]["id"];

export default function MainBenchmarkStudy() {
  const [view, setView] = useState<View>("partial");
  const [selected, setSelected] = useState("WorldSense");

  const config = views.find((item) => item.id === view)!;
  const active = datasets.find((item) => item.name === selected)!;

  return (
    <section id="main-study"
      className="scroll-mt-24 bg-[#09090b] py-24 text-white">

      <div className="mx-auto max-w-7xl px-6">

        <h2 className="text-4xl font-bold tracking-tight md:text-5xl">
          What Do Existing Benchmarks Actually Measure?
        </h2>

        <p className="mt-5 max-w-3xl leading-relaxed text-slate-400">
          We probe five existing audio-visual benchmarks using
          Qwen2.5-Omni-7B and Qwen3-Omni-30B-A3B to investigate
          whether correct answers require both sensory modalities.
        </p>

        <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {[
            ["12,716", "Questions evaluated"],
            ["76.1%", "Solved with partial input"],
            ["3,045", "Questions retained"],
            ["85.0%", "Retained questions still unsolved"],
          ].map(([value, label]) => (
            <div key={label}
              className="rounded-2xl border border-zinc-800
                bg-[#18181b] p-6">
              <div className="text-4xl font-bold text-violet-400">
                {value}
              </div>
              <p className="mt-3 text-sm text-slate-400">
                {label}
              </p>
            </div>
          ))}
        </div>

        <div className="mt-10 rounded-3xl border
          border-zinc-800 bg-[#18181b] p-6 md:p-8">

          <h3 className="text-2xl font-semibold">
            Explore Modality Dependence
          </h3>

          <div className="mt-6 flex flex-wrap gap-3">
            {views.map((item) => (
              <button key={item.id}
                aria-pressed={view === item.id}
                onClick={() => setView(item.id)}
                className={`rounded-xl px-4 py-3 text-sm
                  font-medium transition ${
                    view === item.id
                      ? "bg-violet-600 text-white"
                      : "bg-[#27272a] text-slate-300 hover:bg-zinc-700"
                  }`}>
                {item.label}
              </button>
            ))}
          </div>

          <p className="mt-5 text-sm text-slate-400">
            {config.description}
          </p>

          <div className="mt-10 space-y-6">
            {datasets.map((dataset) => (
              <button
                key={dataset.name}
                aria-pressed={selected === dataset.name}
                onClick={() => setSelected(dataset.name)}
                className={`block w-full rounded-xl border
                  p-4 text-left transition ${
                    selected === dataset.name
                      ? "border-violet-500 bg-[#27272a]"
                      : "border-transparent hover:bg-slate-800"
                  }`}>

                <div className="mb-3 flex items-center justify-between">
                  <span className="font-medium">
                    {dataset.name}
                  </span>
                  <span className="text-xl font-bold">
                    {dataset[view].toFixed(1)}%
                  </span>
                </div>

                <div className="h-9 overflow-hidden rounded-lg
                  bg-[#3f3f46]">
                  <div
                    className="h-full rounded-lg
                      transition-all duration-700"
                    style={{
                      width: `${dataset[view]}%`,
                      backgroundColor: config.color,
                    }}
                  />
                </div>

                <p className="mt-2 text-xs text-slate-400">
                  {dataset.total.toLocaleString("en-US")} total questions
                </p>
              </button>
            ))}
          </div>

          <div className="mt-4 flex justify-between
            px-4 text-xs text-zinc-400">
            {[0, 25, 50, 75, 100].map((value) => (
              <span key={value}>{value}%</span>
            ))}
          </div>

          <div className="mt-8 rounded-2xl border
            border-violet-500/30 bg-violet-500/10 p-6">

            <h3 className="text-xl font-bold text-violet-300">
              {active.name}
            </h3>

            <div className="mt-6 grid grid-cols-2 gap-6
              md:grid-cols-4">
              {[
                [active.total.toLocaleString("en-US"), "Total questions"],
                [`${active.partial}%`, "Partial input solved"],
                [active.remaining.toLocaleString("en-US"), "Remaining questions"],
                [`${active.unsolved}%`, "Unsolved after filtering"],
              ].map(([value, label]) => (
                <div key={label}>
                  <div className="text-2xl font-bold">{value}</div>
                  <div className="mt-2 text-xs text-slate-400">
                    {label}
                  </div>
                </div>
              ))}
            </div>
          </div>

          <p className="mt-5 text-xs leading-relaxed text-slate-400">
            Select a benchmark to inspect its results.
            Partial-input categories may overlap and should not
            be added together. Unsolved-after-filtering rates use
            the remaining questions as the denominator.
          </p>
        </div>

        <div className="mt-8 rounded-3xl border
          border-zinc-800 bg-[#18181b] p-8">

          <h3 className="text-2xl font-semibold">
            Screening Pipeline
          </h3>

          <div className="mt-8 grid gap-4 md:grid-cols-3">
            {[
              ["12,716", "Original Questions", "Five existing benchmarks"],
              ["9,671", "Partial-Input Solved", "Potential modality shortcuts"],
              ["3,045", "Retained Questions", "Evaluate with both modalities"],
            ].map(([value, label, description]) => (
              <div key={label}
                className="rounded-2xl bg-[#27272a] p-6">
                <div className="text-3xl font-bold text-violet-400">
                  {value}
                </div>
                <h4 className="mt-3 font-semibold">{label}</h4>
                <p className="mt-2 text-sm text-slate-400">
                  {description}
                </p>
              </div>
            ))}
          </div>

          <p className="mt-6 leading-relaxed text-slate-400">
            Success with partial inputs suggests potential
            shortcuts. For the remaining questions, failure with
            both modalities does not by itself distinguish
            perceptual failures from reasoning failures.
          </p>
        </div>

        <p className="mt-6 text-xs text-zinc-400">
          Source: Project report, Section 3.3, Table 1.
          December 20, 2026 draft.
        </p>

        <a href="#benchmarks"
          className="mt-6 inline-flex font-medium
            text-violet-400 hover:text-violet-300">
          Explore supplementary benchmark results
        </a>

      </div>
    </section>
  );
}
