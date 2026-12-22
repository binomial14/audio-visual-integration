"use client";

import { useState } from "react";
import MainBenchmarkStudy from "./MainBenchmarkStudy";
import metrics from "@/data/benchmarks.json";

const models = [
    { id: "qwen_av", label: "Qwen Audio + Visual", color: "#8b5cf6" },
    { id: "qwen_audio", label: "Qwen Audio Only", color: "#f59e0b" },
    { id: "qwen_visual", label: "Qwen Visual Only", color: "#3b82f6" },
    { id: "deepseek_visual", label: "DeepSeek Visual Only", color: "#64748b" },
];

const questions: Record<
    string,
    { label: string; baseline: number | null; description: string }
> = {
    MCQ: {
        label: "Multiple Choice",
        baseline: 25,
        description: "Select the correct answer from four options.",
    },
    TrueFalse: {
        label: "True / False",
        baseline: 50,
        description: "Determine whether a statement is true or false.",
    },
    ShortAnswer: {
        label: "Short Answer",
        baseline: null,
        description: "Generate an answer evaluated using normalized exact match.",
    },
    T1: {
        label: "T1 — Temporal Reasoning",
        baseline: 25,
        description: "Identify the action before, during, or after a sound.",
    },
    T3A: {
        label: "T3A — Separate Audio Matching",
        baseline: 100 / 24,
        description: "Match four separate audio clips to four visual segments.",
    },
    T3B: {
        label: "T3B — Sequential Audio Matching",
        baseline: 100 / 24,
        description: "Match sounds played after silent visual segments.",
    },
    T4: {
        label: "T4 — Audio-Visual Consistency",
        baseline: 50,
        description: "Determine whether the audio belongs to the video segment.",
    },
};

const probes = [
    {
        title: "Text Only",
        color: "#64748b",
        input: "Question + answer options",
        purpose: "Detect language priors and answer-option shortcuts.",
    },
    {
        title: "Audio Only",
        color: "#f59e0b",
        input: "Question + audio",
        purpose: "Test whether sound alone provides sufficient evidence.",
    },
    {
        title: "Visual Only",
        color: "#3b82f6",
        input: "Question + silent video",
        purpose: "Detect visual shortcuts without access to sound.",
    },
    {
        title: "Audio + Visual",
        color: "#8b5cf6",
        input: "Question + video + audio",
        purpose: "Evaluate reasoning with both sensory inputs.",
    },
];

const datasets = [
    "EPIC-KITCHENS",
    "AV-SpeakerBench",
    "WorldSense",
];

export default function ResearchSections() {
    const [probe, setProbe] = useState(3);
    const [dataset, setDataset] = useState("EPIC-KITCHENS");
    const [questionType, setQuestionType] = useState("T1");
    const [parsedOnly, setParsedOnly] = useState(false);

    const questionTypes = Object.keys(questions).filter((type) =>
        metrics.some(
            (row) =>
                row.dataset === dataset && row.questionType === type
        )
    );

    const rows = models.flatMap((model) => {
        const record = metrics.find(
            (row) =>
                row.dataset === dataset &&
                row.questionType === questionType &&
                row.experiment === model.id
        );

        if (!record) return [];

        const denominator = parsedOnly
            ? record.total - record.unparsed
            : record.total;

        return [{
            ...record,
            ...model,
            score: denominator > 0
                ? (record.correct / denominator) * 100
                : null,
        }];
    });

    const question = questions[questionType];

    return (
        <>
            {/* Modality probing */}
            <section
                id="probing"
                className="scroll-mt-24 bg-[#09090b] py-24"
            >
                <div className="mx-auto max-w-7xl px-6">
                    <h2 className="text-4xl font-bold tracking-tight">
                        Modality Probing
                    </h2>

                    <p className="mt-4 max-w-3xl text-zinc-300">
                        To investigate whether benchmark questions require
                        both audio and vision, we evaluate models under
                        different input conditions.
                    </p>

                    <div className="mt-10 rounded-3xl border
            border-zinc-800 bg-[#09090b] p-6 md:p-10">

                        <div className="mx-auto max-w-md rounded-2xl
              bg-[#18181b] p-6 text-center text-white">
                            <h3 className="text-xl font-semibold">
                                Same benchmark question
                            </h3>
                            <p className="mt-2 text-sm text-slate-400">
                                Change the available evidence
                            </p>
                        </div>

                        <div className="py-5 text-center text-2xl
              text-slate-400">
                            ↓
                        </div>

                        <div className="grid gap-4 sm:grid-cols-2
              lg:grid-cols-4">
                            {probes.map((item, index) => (
                                <button
                                    key={item.title}
                                    aria-pressed={probe === index}
                                    onClick={() => setProbe(index)}
                                    className="rounded-2xl border bg-[#18181b]
                    p-6 text-left transition hover:shadow-lg"
                                    style={{
                                        borderColor: probe === index
                                            ? item.color
                                            : "#27272a",
                                        boxShadow: probe === index
                                            ? `0 0 0 2px ${item.color}25`
                                            : undefined,
                                    }}
                                >
                                    <div
                                        className="mb-4 h-2 w-12 rounded-full"
                                        style={{ backgroundColor: item.color }}
                                    />

                                    <h3 className="font-bold">{item.title}</h3>

                                    <p className="mt-3 text-sm text-zinc-400">
                                        {item.input}
                                    </p>
                                </button>
                            ))}
                        </div>

                        <div className="py-5 text-center text-2xl
              text-slate-400">
                            ↓
                        </div>

                        <div className="rounded-2xl bg-[#18181b] p-6">
                            <h3
                                className="text-xl font-bold"
                                style={{ color: probes[probe].color }}
                            >
                                {probes[probe].title}
                            </h3>

                            <p className="mt-3 text-zinc-300">
                                {probes[probe].purpose}
                            </p>
                        </div>

                        <div className="mt-5 rounded-2xl bg-violet-500/10
              p-6 text-center">
                            <h3 className="font-bold text-violet-300">
                                Compare predictions across input conditions
                            </h3>

                            <p className="mt-2 text-sm text-zinc-300">
                                Correct answers under restricted inputs
                                may indicate modality shortcuts.
                            </p>
                        </div>
                    </div>
                </div>
            </section>

            <MainBenchmarkStudy />

      {/* Benchmark dashboard */}
            <section
                id="benchmarks"
                className="scroll-mt-24 bg-[#09090b] py-24"
            >
                <div className="mx-auto max-w-7xl px-6">

                    <h2 className="text-4xl font-bold tracking-tight">
                        Supplementary Benchmark Explorer
                    </h2>

                    <p className="mt-4 max-w-3xl text-zinc-300">
                        Explore empirical results from three datasets
                        and four model-input configurations.
                    </p>

                    <div className="mt-8 grid gap-4 sm:grid-cols-3">
                        {[
                            ["3", "Datasets in this experiment"],
                            ["4", "Model-input configurations"],
                            ["16,408", "Inference records"],
                        ].map(([value, label]) => (
                            <div
                                key={label}
                                className="rounded-2xl border border-zinc-800
                  bg-[#18181b] p-6"
                            >
                                <div className="text-4xl font-bold
                  text-violet-400">
                                    {value}
                                </div>
                                <p className="mt-2 text-sm text-zinc-400">
                                    {label}
                                </p>
                            </div>
                        ))}
                    </div>

                    <div className="mt-8 rounded-3xl border
            border-zinc-800 bg-[#18181b] p-6 md:p-8">

                        <div className="grid gap-4 md:grid-cols-2">
                            <label className="text-sm font-semibold">
                                Dataset

                                <select
                                    value={dataset}
                                    onChange={(event) => {
                                        const next = event.target.value;
                                        setDataset(next);
                                        setQuestionType(
                                            next === "EPIC-KITCHENS" ? "T1" : "MCQ"
                                        );
                                    }}
                                    className="mt-2 w-full rounded-xl
                    border border-zinc-800 bg-[#18181b] p-3"
                                >
                                    {datasets.map((name) => (
                                        <option key={name} value={name}>
                                            {name}
                                        </option>
                                    ))}
                                </select>
                            </label>

                            <label className="text-sm font-semibold">
                                Question Type

                                <select
                                    value={questionType}
                                    onChange={(event) =>
                                        setQuestionType(event.target.value)
                                    }
                                    className="mt-2 w-full rounded-xl
                    border border-zinc-800 bg-[#18181b] p-3"
                                >
                                    {questionTypes.map((type) => (
                                        <option key={type} value={type}>
                                            {questions[type].label}
                                        </option>
                                    ))}
                                </select>
                            </label>
                        </div>

                        <p className="mt-5 text-sm text-zinc-400">
                            {question.description}
                        </p>

                        <label className="mt-5 flex items-center gap-3
              text-sm font-medium">
                            <input
                                type="checkbox"
                                checked={parsedOnly}
                                onChange={(event) =>
                                    setParsedOnly(event.target.checked)
                                }
                                className="h-4 w-4 accent-violet-600"
                            />
                            Calculate accuracy using parsed answers only
                        </label>

                        {/* Accuracy bars */}
                        <div className="mt-10 space-y-7">
                            {rows.map((row) => (
                                <div key={row.id}>
                                    <div className="mb-2 flex
                    items-center justify-between gap-3">
                                        <span className="font-semibold">
                                            {row.label}
                                        </span>

                                        <span className="font-bold">
                                            {row.score === null
                                                ? "N/A"
                                                : `${row.score.toFixed(2)}%`}
                                        </span>
                                    </div>

                                    <div className="relative h-10
                    rounded-lg bg-[#27272a]">

                                        <div
                                            className="h-full rounded-lg
                        transition-all duration-700"
                                            style={{
                                                width: `${row.score ?? 0}%`,
                                                backgroundColor: row.color,
                                            }}
                                        />

                                        {question.baseline !== null && (
                                            <div
                                                className="absolute inset-y-0
                          border-l-2 border-dashed
                          border-zinc-500"
                                                style={{
                                                    left: `${question.baseline}%`,
                                                }}
                                            />
                                        )}
                                    </div>

                                    <p className="mt-2 text-xs text-zinc-400">
                                        {row.correct} correct ·
                                        {" "}{row.incorrect} incorrect ·
                                        {" "}{row.unparsed} unparsed
                                    </p>
                                </div>
                            ))}
                        </div>

                        <div className="mt-3 flex justify-between
              text-xs text-slate-400">
                            {[0, 25, 50, 75, 100].map((value) => (
                                <span key={value}>{value}%</span>
                            ))}
                        </div>

                        {question.baseline !== null && (
                            <p className="mt-5 text-sm text-zinc-400">
                                Dashed line: uniform random guessing baseline
                                ({question.baseline.toFixed(2)}%).
                            </p>
                        )}

                        {parsedOnly && (
                            <p className="mt-4 rounded-xl bg-amber-500/10
                p-4 text-sm text-amber-200">
                                Parsed-only accuracy excludes unparsed
                                responses and may introduce selection bias.
                            </p>
                        )}

                        {/* Counts table */}
                        <div className="mt-10 overflow-x-auto">
                            <table className="w-full text-left text-sm">
                                <thead className="bg-[#27272a]
                  text-zinc-300">
                                    <tr>
                                        {[
                                            "Model",
                                            "Total",
                                            "Correct",
                                            "Incorrect",
                                            "Unparsed",
                                        ].map((heading) => (
                                            <th key={heading} className="p-3">
                                                {heading}
                                            </th>
                                        ))}
                                    </tr>
                                </thead>

                                <tbody>
                                    {rows.map((row) => (
                                        <tr
                                            key={row.id}
                                            className="border-b border-zinc-800"
                                        >
                                            <td className="p-3">{row.label}</td>
                                            <td className="p-3">{row.total}</td>
                                            <td className="p-3 text-green-400">
                                                {row.correct}
                                            </td>
                                            <td className="p-3">{row.incorrect}</td>
                                            <td className="p-3 text-orange-400">
                                                {row.unparsed}
                                            </td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>

                    </div>
                </div>
            </section>
        </>
    );
}