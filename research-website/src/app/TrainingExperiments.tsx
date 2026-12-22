"use client";

import { useState } from "react";

const benchmarks = [
  { name: "DAVE", av: [33.6, 37.0], question: [18.7, 26.8] },
  { name: "Daily-Omni", av: [58.6, 44.4], question: [33.5, 30.9] },
  { name: "WorldSense", av: [44.4, 40.6], question: [23.7, 29.4] },
  { name: "AV-Odyssey", av: [26.1, 26.8], question: [24.2, 24.9] },
  { name: "AVHBench", av: [72.7, 68.2], question: [50.6, 52.2] }
];

const validation = [
  { name: "Augmented AV", all: 77.3, both: 71.1, none: 39.0 },
  { name: "Perception Control", all: 60.0, both: 57.1, none: 34.5 },
  { name: "Audio Training", all: 58.5, both: 53.3, none: 35.0 },
  { name: "Visual Training", all: 57.1, both: 56.8, none: 35.3 },
  { name: "Question-only Training", all: 46.7, both: 48.8, none: 46.7 }
];

const steps = [
  {
    title: "Read Event Annotations",
    description: "Identify cheering and clapping from timestamped audio annotations."
  },
  {
    title: "Align Temporal Boundaries",
    description: "Cheering ends at 4 seconds. Clapping starts at 7 seconds. Retrieve visual evidence within this interval."
  },
  {
    title: "Generate Reasoning Supervision",
    description: "Convert temporal alignment into a question, intermediate reasoning steps, and an answer."
  }
];

const panel =
  "rounded-3xl border border-zinc-800 bg-zinc-900 p-6 md:p-8";

function button(active: boolean) {
  return active
    ? "rounded-xl bg-violet-600 px-4 py-3 text-sm font-medium text-white"
    : "rounded-xl border border-zinc-700 px-4 py-3 text-sm text-zinc-400 hover:bg-zinc-800";
}

function Bar({
  label,
  value,
  color
}: {
  label: string;
  value: number;
  color: string;
}) {
  return (
    <div className="space-y-2">
      <div className="flex justify-between gap-3 text-sm">
        <span>{label}</span>
        <span className="tabular-nums">{value.toFixed(1)}%</span>
      </div>
      <div className="h-4 overflow-hidden rounded-full bg-zinc-800">
        <div
          className="h-full rounded-full transition-all duration-500"
          style={{ width: `${value}%`, backgroundColor: color }}
        />
      </div>
    </div>
  );
}

export default function TrainingExperiments() {
  const [step, setStep] = useState(0);
  const [tab, setTab] = useState<"validation" | "controlled" | "benchmarks">("benchmarks");
  const [scope, setScope] = useState<"all" | "both" | "none">("all");
  const [input, setInput] = useState<"av" | "question">("av");

  return (
    <section id="training" className="scroll-mt-24 bg-zinc-950 px-6 py-24 text-white">

      <div className="mx-auto max-w-7xl">

        <h2 className="text-4xl font-bold md:text-5xl">
          Learning to Reason Across Modalities
        </h2>

        <p className="mt-4 max-w-3xl text-lg text-zinc-400">
          Transforming annotated audio-visual events into structured
          reasoning supervision.
        </p>

        <div className="my-10 grid grid-cols-2 gap-4 lg:grid-cols-4">
          {[
            ["25,902", "Event Tables"],
            ["122,586", "Candidate Questions"],
            ["32,062", "Retained Questions"],
            ["22,694", "Training Questions"]
          ].map(([number, label]) => (
            <div key={label} className="rounded-2xl border border-zinc-800 bg-zinc-900 p-5">
              <p className="text-3xl font-bold text-violet-400">
                {number}
              </p>
              <p className="mt-2 text-sm text-zinc-400">{label}</p>
            </div>
          ))}
        </div>

        <div className={panel}>

          <h3 className="text-2xl font-semibold">
            Training Data Composition
          </h3>

          <div className="mt-6 flex h-12 overflow-hidden rounded-xl">
            {[
              [12037, "#2563eb"],
              [6004, "#7c3aed"],
              [4653, "#0891b2"]
            ].map(([count, color], i) => (
              <div
                key={i}
                style={{
                  width: `${Number(count) / 22694 * 100}%`,
                  backgroundColor: String(color)
                }}
                className="flex items-center justify-center text-sm font-semibold"
              >
                {i + 1} Step{i > 0 ? "s" : ""}
              </div>
            ))}
          </div>

          <div className="mt-6 grid grid-cols-3 gap-4">
            {[
              ["One Step", "12,037"],
              ["Two Steps", "6,004"],
              ["Three Steps", "4,653"]
            ].map(([label, count]) => (
              <div key={label}>
                <p className="text-2xl font-bold">{count}</p>
                <p className="text-sm text-zinc-400">{label}</p>
              </div>
            ))}
          </div>

          <p className="mt-6 text-sm text-zinc-400">
            9,368 questions use held-out videos. Across all splits,
            42.1% of reasoning programs access both streams.
          </p>

        </div>

        <div className={"mt-8 " + panel}>

          <h3 className="text-2xl font-semibold">
            Interactive Event-to-Question Generator
          </h3>

          <div className="my-6 flex flex-wrap gap-2">
            {steps.map((s, i) => (
              <button
                key={s.title}
                onClick={() => setStep(i)}
                className={button(step === i)}
              >
                {i + 1}. {s.title}
              </button>
            ))}
          </div>

          <div className="overflow-x-auto">
            <div className="min-w-[480px]">

              <div className="mb-3 flex justify-between text-xs text-zinc-400">
                {Array.from({ length: 11 }, (_, i) => (
                  <span key={i}>{i}s</span>
                ))}
              </div>

              <div className="relative overflow-hidden rounded-xl bg-black/40 p-4">

                {step >= 1 && (
                  <div
                    className="pointer-events-none absolute inset-y-0 border-x border-violet-500 bg-violet-500/10"
                    style={{ left: "40%", width: "30%" }}
                  />
                )}

                <p className="mb-2 text-sm text-orange-400">
                  Audio Events
                </p>

                <div className="relative h-12">
                  <div
                    className="absolute flex h-full items-center justify-center rounded-lg bg-orange-600 text-sm"
                    style={{ left: "10%", width: "30%" }}
                  >
                    Cheering
                  </div>
                  <div
                    className="absolute flex h-full items-center justify-center rounded-lg bg-orange-600 text-sm"
                    style={{ left: "70%", width: "20%" }}
                  >
                    Clapping
                  </div>
                </div>

                <p className="mb-2 mt-7 text-sm text-blue-400">
                  Visual Evidence
                </p>

                <div className="relative h-12">
                  <div
                    className="absolute flex h-full items-center justify-center rounded-lg bg-blue-600 text-sm"
                    style={{ left: "40%", width: "30%" }}
                  >
                    A person speaking
                  </div>
                </div>

              </div>
            </div>
          </div>

          <div className="mt-6 rounded-xl border border-zinc-800 bg-zinc-950 p-5">

            <h4 className="font-semibold text-violet-400">
              {steps[step].title}
            </h4>

            <p className="mt-2 text-zinc-300">
              {steps[step].description}
            </p>

            {step === 2 && (
              <div className="mt-5 space-y-4">
                <p>
                  <strong>Question:</strong> What can you see between
                  the end of cheering and the start of clapping?
                </p>
                <p>
                  <strong>Reasoning:</strong> Cheering ends at 4s
                  and clapping starts at 7s. Examine visual evidence
                  between these boundaries.
                </p>
                <p className="rounded-xl bg-emerald-500/10 p-4 text-emerald-400">
                  Ground Truth: A person speaking.
                </p>
              </div>
            )}

          </div>

          <button
            className={"mt-4 " + button(true)}
            onClick={() => setStep((step + 1) % 3)}
          >
            {step === 2 ? "Restart" : "Next Step"}
          </button>

        </div>

        <h2 className="mb-4 mt-20 text-4xl font-bold">
          Fine-tuning and Generalization
        </h2>

        <p className="text-zinc-400">
          Qwen2.5-Omni-7B | Rank-16 LoRA | One Training Epoch
        </p>

        <div className="my-6 flex flex-wrap gap-2">
          {([
            ["validation", "Validation"],
            ["controlled", "Four-Ball Task"],
            ["benchmarks", "Existing Benchmarks"]
          ] as const).map(([value, label]) => (
            <button
              key={value}
              className={button(tab === value)}
              onClick={() => setTab(value)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className={panel}>

          {tab === "validation" && (
            <div className="space-y-6">

              <div className="flex flex-wrap gap-2">
                {([
                  ["all", "All Questions"],
                  ["both", "Two-stream Subset"],
                  ["none", "No Media"]
                ] as const).map(([value, label]) => (
                  <button
                    key={value}
                    onClick={() => setScope(value)}
                    className={button(scope === value)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {validation.map(row => (
                <Bar
                  key={row.name}
                  label={row.name}
                  value={row[scope]}
                  color={row.name === "Augmented AV" ? "#8b5cf6" : "#64748b"}
                />
              ))}

              <p className="text-sm text-zinc-400">
                Evaluated on 1,000 held-out questions using normalized
                exact match. The control comparison does not isolate
                reasoning supervision from differences in training data.
              </p>

            </div>
          )}

          {tab === "controlled" && (
            <div className="space-y-6">

              <div className="rounded-xl bg-emerald-500/10 p-6">
                <p className="text-4xl font-bold text-emerald-400">
                  +16.3 pp
                </p>
                <p className="mt-2 text-zinc-400">
                  Improvement under the same reasoning prompt
                </p>
              </div>

              <Bar label="Untuned Direct" value={25.6} color="#64748b" />
              <Bar label="Untuned + Reasoning" value={23.1} color="#64748b" />
              <Bar label="Fine-tuned + Reasoning" value={39.4} color="#8b5cf6" />

              <p className="text-sm text-zinc-400">
                Random baseline: 25%. No synthetic four-ball
                examples were included in the training set.
              </p>

            </div>
          )}

          {tab === "benchmarks" && (
            <div className="space-y-7">

              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => setInput("av")}
                  className={button(input === "av")}
                >
                  Audio + Visual
                </button>

                <button
                  onClick={() => setInput("question")}
                  className={button(input === "question")}
                >
                  Question Only
                </button>
              </div>

              {benchmarks.map(b => {
                const [before, after] = b[input];
                const delta = after - before;

                return (
                  <div key={b.name} className="space-y-3 border-b border-zinc-800 pb-6">

                    <div className="flex justify-between">
                      <h4 className="font-semibold">{b.name}</h4>
                      <span className={delta >= 0 ? "text-emerald-400" : "text-red-400"}>
                        {delta >= 0 ? "+" : ""}{delta.toFixed(1)} pp
                      </span>
                    </div>

                    <Bar label="Untuned" value={before} color="#64748b" />
                    <Bar label="Augmented" value={after} color="#8b5cf6" />

                  </div>
                );
              })}

              <p className="text-sm text-zinc-400">
                Targeted reasoning supervision improves selected tasks
                but does not consistently generalize across benchmarks.
              </p>

            </div>
          )}

        </div>

        <p className="mt-4 text-xs text-zinc-500">
          Source: Project report, Section 5, Figure 2 and Tables 3-4.
        </p>

      </div>
    </section>
  );
}
