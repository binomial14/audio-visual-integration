"use client";

import { useState } from "react";
import data from "../data/modality-pairs.json";

export default function ModalityComparison() {
  const [dataset, setDataset] = useState("EPIC-KITCHENS");
  const [type, setType] = useState("All");
  const [comparison, setComparison] = useState("visual");

  const datasets = [...new Set(data.map(d => d.dataset))];

  const types = [...new Set(
    data.filter(d => d.dataset === dataset).map(d => d.type)
  )];

  const current = data.find(d =>
    d.dataset === dataset &&
    d.type === type &&
    d.comparison === comparison
  );

  if (!current) return null;

  const valid = current.total - current.unparsed;

  const gain = valid
    ? (current.avOnly - current.singleOnly) / valid * 100
    : null;

  const bars = [
    {
      label: "Both Correct",
      value: current.bothCorrect,
      color: "#22c55e"
    },
    {
      label: "AV Only Correct",
      value: current.avOnly,
      color: "#8b5cf6"
    },
    {
      label: "Single Modality Only Correct",
      value: current.singleOnly,
      color: "#f59e0b"
    },
    {
      label: "Both Incorrect",
      value: current.bothIncorrect,
      color: "#71717a"
    },
    {
      label: "Unparsed",
      value: current.unparsed,
      color: "#52525b"
    }
  ];

  const field =
    "w-full rounded-xl border border-zinc-700 bg-zinc-950 p-3 text-white";

  return (
    <section
      id="modality-comparison"
      className="bg-zinc-950 px-6 py-24 text-white"
    >
      <div className="mx-auto max-w-7xl">

        <h2 className="text-4xl font-bold">
          Modality Comparison Lab
        </h2>

        <p className="mt-4 max-w-3xl text-lg text-zinc-400">
          Does providing both audio and visual information
          improve performance on the same questions?
        </p>

        <div className="mt-8 rounded-3xl border border-zinc-800 bg-zinc-900 p-6 md:p-8">

          <div className="grid gap-4 md:grid-cols-3">

            <label className="space-y-2">
              <span className="text-sm text-zinc-400">
                Dataset
              </span>
              <select
                className={field}
                value={dataset}
                onChange={e => {
                  setDataset(e.target.value);
                  setType("All");
                }}
              >
                {datasets.map(d =>
                  <option key={d}>{d}</option>
                )}
              </select>
            </label>

            <label className="space-y-2">
              <span className="text-sm text-zinc-400">
                Question Type
              </span>
              <select
                className={field}
                value={type}
                onChange={e => setType(e.target.value)}
              >
                {types.map(t =>
                  <option key={t}>{t}</option>
                )}
              </select>
            </label>

            <label className="space-y-2">
              <span className="text-sm text-zinc-400">
                Comparison
              </span>
              <select
                className={field}
                value={comparison}
                onChange={e => setComparison(e.target.value)}
              >
                <option value="visual">AV vs Visual Only</option>
                <option value="audio">AV vs Audio Only</option>
              </select>
            </label>

          </div>

          <div className="mt-8 grid gap-4 sm:grid-cols-3">

            {[
              ["Improved with AV", current.avOnly, "text-violet-400"],
              ["Single Modality Better", current.singleOnly, "text-amber-400"],
              ["Net Accuracy Difference",
                gain === null
                  ? "N/A"
                  : `${gain > 0 ? "+" : ""}${gain.toFixed(2)} pp`,
                "text-white"]
            ].map(([label, value, color]) => (
              <div
                key={label}
                className="rounded-2xl border border-zinc-800 bg-zinc-950 p-6"
              >
                <p className="text-sm text-zinc-400">
                  {label}
                </p>
                <p className={`mt-3 text-4xl font-bold ${color}`}>
                  {value}
                </p>
              </div>
            ))}

          </div>

          <div className="mt-10 space-y-6">
            {bars.map(bar => (
              <div key={bar.label}>
                <div className="mb-2 flex justify-between gap-4">
                  <span>{bar.label}</span>
                  <span className="tabular-nums text-zinc-300">
                    {bar.value} / {current.total}
                    {" "}
                    ({(bar.value / current.total * 100).toFixed(1)}%)
                  </span>
                </div>

                <div className="h-5 overflow-hidden rounded-full bg-zinc-800">
                  <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{
                      width: `${bar.value / current.total * 100}%`,
                      backgroundColor: bar.color
                    }}
                  />
                </div>
              </div>
            ))}
          </div>

          <p className="mt-8 text-sm leading-relaxed text-zinc-400">
            Model: Qwen2.5-Omni-3B.
            Net accuracy difference is calculated using jointly
            parsed predictions only ({valid} questions).
            Correctness differences alone do not demonstrate
            successful cross-modal reasoning.
          </p>

        </div>
      </div>
    </section>
  );
}
