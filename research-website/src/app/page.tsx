"use client";

import References from "./References";
import TrainingExperiments from "./TrainingExperiments";
import ModalityComparison from "./ModalityComparison";
import MediaExplorer from "./MediaExplorer";
import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import ResearchSections from "./ResearchSections";
import {
  GitBranch,
  ArrowDown,
  Play,
  Eye,
  Headphones,
  Layers,
} from "lucide-react";

type Mode = "visual" | "audio" | "av";

const categories = [
  { name: "Before a sound", kept: 264, removed: 28 },
  { name: "During a sound", kept: 190, removed: 102 },
  { name: "After a sound", kept: 249, removed: 43 },
];

const balls = [
  { name: "Red", color: "#EF4444", time: 0.9 },
  { name: "Blue", color: "#3B82F6", time: 1.8 },
  { name: "Green", color: "#22C55E", time: 2.7 },
  { name: "Yellow", color: "#EAB308", time: 3.6 },
];

const modes: { id: Mode; label: string }[] = [
  { id: "visual", label: "Visual Only" },
  { id: "audio", label: "Audio Only" },
  { id: "av", label: "Audio + Visual" },
];

export default function Home() {
  const [mode, setMode] = useState<Mode>("av");
  const [elapsed, setElapsed] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [answer, setAnswer] = useState<string | null>(null);
  const [error, setError] = useState("");

  const frame = useRef(0);
  const audio = useRef<AudioContext | null>(null);

  useEffect(() => {
    return () => {
      cancelAnimationFrame(frame.current);
      if (audio.current?.state !== "closed") {
        void audio.current?.close();
      }
    };
  }, []);

  async function playDemo() {
    setPlaying(true);
    setElapsed(0);
    setAnswer(null);
    setError("");

    try {
      if (mode !== "visual") {
        const context = new AudioContext();
        audio.current = context;

        await context.resume();

        const oscillator = context.createOscillator();
        const gain = context.createGain();

        oscillator.frequency.value = 600;
        oscillator.connect(gain);
        gain.connect(context.destination);

        const soundTime = context.currentTime + 2.7;

        gain.gain.setValueAtTime(0.15, soundTime);
        gain.gain.exponentialRampToValueAtTime(
          0.001,
          soundTime + 0.18
        );

        oscillator.start(soundTime);
        oscillator.stop(soundTime + 0.18);
      }
    } catch {
      setError("Audio could not be played. Please try again.");
      setPlaying(false);
      return;
    }

    const start = performance.now();

    function tick(now: number) {
      const time = Math.min((now - start) / 1000, 4.2);
      setElapsed(time);

      if (time < 4.2) {
        frame.current = requestAnimationFrame(tick);
      } else {
        setPlaying(false);

        if (audio.current?.state !== "closed") {
          void audio.current?.close();
        }
      }
    }

    frame.current = requestAnimationFrame(tick);
  }

  return (
    <main className="min-h-screen bg-[#09090b] text-zinc-100">

      {/* Navigation */}
      <header className="sticky top-0 z-50 border-b border-zinc-800 bg-[#09090b]/95 backdrop-blur">
        <nav className="mx-auto flex max-w-7xl items-center justify-between px-6 py-5">

          <a href="#" className="text-lg font-bold tracking-tight">
            AV<span className="text-violet-400">Research</span>
          </a>

          <div className="hidden items-center gap-8 text-sm font-medium md:flex">
            <a href="#research">Research</a>
            <a href="#demo">Interactive Demo</a>
            <a href="#filtering">Dataset Filtering</a>
            <a href="#probing">Method</a>
            <a href="#main-study">Results</a>
          </div>

          <a
            href="https://github.com/binomial14/cv_final"
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-2 rounded-xl border border-zinc-800 px-4 py-2 text-sm"
          >
            <GitBranch size={18} />
            GitHub
          </a>

        </nav>
      </header>

      {/* Hero */}
      <section
        id="research"
        className="mx-auto max-w-7xl px-6 pb-20 pt-24 md:pt-32"
      >
        <div className="grid items-center gap-14 lg:grid-cols-2">

          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <p className="mb-6 text-sm font-semibold tracking-widest text-violet-400">
              NYU COURANT · COMPUTER VISION RESEARCH
            </p>

            <h1 className="text-5xl font-bold leading-[1.08] tracking-tight md:text-7xl">
              What Do Audio-Visual Benchmarks
              <span className="text-violet-400"> Measure?</span>
            </h1>
<div id="authors" className="mt-7">
  <div className="flex flex-wrap gap-x-5 gap-y-2 text-lg font-semibold text-violet-400">
    <span>Liang-Yuan Wu</span>
    <span>Jason Chen</span>
    <span>Shao-Fu Cheng</span>
    <span>Jerry Lu</span>
  </div>

  <p className="mt-3 text-base font-medium text-zinc-200">
    New York University
  </p>

  <p className="mt-1 text-sm text-zinc-400">
    CSCI-GA 2271 Computer Vision · Fall 2026
  </p>
</div>

            <p className="mt-7 max-w-xl text-lg leading-relaxed text-zinc-300">
              Does answering an audio-visual question correctly
              demonstrate genuine multimodal understanding?
              We investigate modality shortcuts and the challenges
              of integrating sound with visual events.
            </p>

            <a
              href="#demo"
              className="mt-8 inline-flex items-center gap-3 rounded-xl bg-violet-600 px-6 py-4 font-medium text-white transition hover:bg-violet-700"
            >
              Explore the research
              <ArrowDown size={18} />
            </a>
          </motion.div>

          {/* Research illustration */}
          <div className="rounded-3xl bg-[#09090b] p-8 text-white shadow-xl">

            <div className="grid grid-cols-2 gap-4">

              <div className="rounded-2xl border border-blue-400/20 bg-blue-500/10 p-5">
                <Eye className="mb-5 text-blue-400" size={28} />
                <h3 className="font-semibold">Visual</h3>
                <p className="mt-2 text-sm text-slate-400">
                  Objects, actions and event order
                </p>

                <div className="mt-8 flex h-20 items-end justify-between">
                  {balls.map((ball, index) => (
                    <motion.div
                      key={ball.name}
                      animate={{ y: [-30, 0, -30] }}
                      transition={{
                        duration: 2,
                        delay: index * 0.3,
                        repeat: Infinity,
                      }}
                      className="h-9 w-9 rounded-full"
                      style={{ backgroundColor: ball.color }}
                    />
                  ))}
                </div>
              </div>

              <div className="rounded-2xl border border-orange-400/20 bg-orange-500/10 p-5">
                <Headphones className="mb-5 text-orange-400" size={28} />
                <h3 className="font-semibold">Audio</h3>
                <p className="mt-2 text-sm text-slate-400">
                  Sound identity and timing
                </p>

                <div className="mt-8 flex h-20 items-center justify-center gap-1">
                  {Array.from({ length: 19 }, (_, i) => (
                    <motion.div
                      key={i}
                      animate={{ scaleY: [0.3, 1, 0.3] }}
                      transition={{
                        duration: 0.8 + (i % 4) * 0.2,
                        repeat: Infinity,
                        delay: i * 0.06,
                      }}
                      className="w-1.5 rounded-full bg-orange-400"
                      style={{ height: 15 + (i * 13) % 60 }}
                    />
                  ))}
                </div>
              </div>

            </div>

            <div className="py-5 text-center text-zinc-400">↓</div>

            <div className="rounded-2xl border border-violet-500/30 bg-violet-500/10 p-6">
              <Layers className="mb-4 text-violet-400" />
              <h3 className="text-xl font-semibold">
                Audio-Visual Reasoning
              </h3>
              <p className="mt-2 text-sm text-slate-400">
                Combine complementary evidence across modalities.
              </p>
            </div>

          </div>
        </div>

        {/* Research statistics */}
        <div className="mt-20 grid grid-cols-2 gap-6 border-t border-zinc-800 pt-10 md:grid-cols-4">
          {[
            ["12,716", "Main study questions"],
            ["76.1%", "Solved with partial input"],
            ["3,045", "Retained benchmark questions"],
            ["160", "Controlled synthetic clips"],
          ].map(([value, label]) => (
            <div key={label}>
              <div className="text-4xl font-bold tracking-tight">
                {value}
              </div>
              <div className="mt-2 text-sm text-zinc-400">
                {label}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Interactive experiment */}
      <section id="demo" className="scroll-mt-24 bg-[#09090b] py-24">

        <div className="mx-auto max-w-7xl px-6">

          <h2 className="text-4xl font-bold tracking-tight">
            Can you solve it with one modality?
          </h2>

          <p className="mt-4 max-w-2xl text-zinc-300">
            Switch between sensory inputs and try identifying
            which ball lands when the sound occurs.
          </p>

          <div className="mt-10 rounded-3xl border border-zinc-800 p-6 md:p-8">

            <div className="flex flex-wrap gap-3">
              {modes.map((item) => (
                <button
                  key={item.id}
                  disabled={playing}
                  aria-pressed={mode === item.id}
                  onClick={() => {
                    setMode(item.id);
                    setElapsed(0);
                    setAnswer(null);
                    setError("");
                  }}
                  className={`rounded-xl px-5 py-3 text-sm font-medium transition ${mode === item.id
                    ? "bg-violet-600 text-white"
                    : "bg-[#27272a] text-zinc-300 hover:bg-zinc-700"
                    }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="relative mt-6 flex h-72 items-center justify-center overflow-hidden rounded-2xl bg-[#09090b]">

              {mode !== "audio" ? (
                <div className="flex w-full max-w-lg justify-around px-6">

                  {balls.map((ball) => {
                    const progress = Math.max(
                      0,
                      Math.min(1, (elapsed - ball.time + 0.65) / 0.65)
                    );

                    return (
                      <div
                        key={ball.name}
                        className="relative flex h-48 w-16 justify-center border-b border-zinc-500"
                      >
                        <div
                          className="absolute h-12 w-12 rounded-full shadow-lg"
                          style={{
                            backgroundColor: ball.color,
                            top: 10 + progress * 133,
                          }}
                        />
                      </div>
                    );
                  })}

                </div>
              ) : (
                <div className="text-center text-slate-400">
                  <Headphones size={48} className="mx-auto mb-4" />
                  Visual input is hidden.
                </div>
              )}

            </div>

            <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-[#27272a]">
              <div
                className="h-full bg-violet-600"
                style={{ width: `${(elapsed / 4.2) * 100}%` }}
              />
            </div>

            <button
              onClick={() => void playDemo()}
              disabled={playing}
              className="mt-6 flex items-center gap-2 rounded-xl bg-violet-600 px-6 py-3 text-white disabled:opacity-50"
            >
              <Play size={18} />
              {playing ? "Playing..." : "Play experiment"}
            </button>

            {error && <p className="mt-3 text-red-400">{error}</p>}

            <h3 className="mt-8 text-xl font-semibold">
              Which ball lands when the sound occurs?
            </h3>

            <div className="mt-4 grid grid-cols-2 gap-3 md:grid-cols-4">
              {balls.map((ball) => (
                <button
                  key={ball.name}
                  disabled={elapsed < 4.2}
                  onClick={() => setAnswer(ball.name)}
                  className={`flex items-center justify-center gap-2 rounded-xl border p-4 disabled:opacity-40 ${answer === ball.name
                    ? "border-violet-600 bg-violet-500/10"
                    : "border-zinc-800 hover:bg-zinc-800"
                    }`}
                >
                  <span
                    className="h-4 w-4 rounded-full"
                    style={{ backgroundColor: ball.color }}
                  />
                  {ball.name}
                </button>
              ))}
            </div>

            {answer && (
              <div
                role="status"
                className="mt-5 rounded-xl bg-violet-500/10 p-5"
              >
                <p className="font-semibold">
                  {answer === "Green" ? "Correct!" : "Not quite."}
                  {" "}The answer is Green.
                </p>
                <p className="mt-2 text-sm text-zinc-300">
                  Visual input reveals the landing sequence. Audio
                  provides the timing cue. Together, they identify
                  the corresponding ball.
                </p>
              </div>
            )}

            <p className="mt-6 text-xs text-zinc-400">
              Illustrative browser-based demonstration, not an
              original Unity benchmark sample.
            </p>

          </div>
        </div>
      </section>

      {/* EPIC-KITCHENS filtering */}
      <section id="filtering" className="scroll-mt-24 py-24">

        <div className="mx-auto max-w-7xl px-6">

          <h2 className="text-4xl font-bold tracking-tight">
            Removing Visual Shortcuts
          </h2>

          <p className="mt-4 max-w-3xl text-zinc-300">
            We tested 876 EPIC-KITCHENS multiple-choice questions
            using Qwen3-VL-4B without audio. Each question was
            evaluated under three answer-option permutations.
          </p>

          <div className="mt-10 grid gap-5 md:grid-cols-3">
            {[
              ["876", "Original questions"],
              ["173", "Removed questions"],
              ["703", "Retained questions"],
            ].map(([value, label]) => (
              <div
                key={label}
                className="rounded-2xl border border-zinc-800 bg-[#18181b] p-7"
              >
                <div className="text-5xl font-bold text-violet-400">
                  {value}
                </div>
                <div className="mt-3 text-zinc-400">{label}</div>
              </div>
            ))}
          </div>

          <div className="mt-8 rounded-3xl border border-zinc-800 bg-[#18181b] p-8">

            <div className="mb-8 flex gap-6 text-sm">
              <span className="text-violet-400">● Retained</span>
              <span className="text-orange-400">● Removed</span>
            </div>

            {categories.map((category) => (
              <div key={category.name} className="mb-8">

                <div className="mb-3 flex items-center justify-between">
                  <span className="font-medium">
                    {category.name}
                  </span>
                  <span className="font-semibold text-orange-400">
                    {(category.removed / 292 * 100).toFixed(2)}%
                    {" "}removed
                  </span>
                </div>

                <div className="flex h-11 overflow-hidden rounded-lg bg-[#27272a]">

                  <motion.div
                    initial={{ width: 0 }}
                    whileInView={{
                      width: `${category.kept / 292 * 100}%`,
                    }}
                    viewport={{ once: true }}
                    transition={{ duration: 1 }}
                    className="flex items-center justify-center bg-violet-600 text-sm font-semibold text-white"
                  >
                    {category.kept}
                  </motion.div>

                  <motion.div
                    initial={{ width: 0 }}
                    whileInView={{
                      width: `${category.removed / 292 * 100}%`,
                    }}
                    viewport={{ once: true }}
                    transition={{ duration: 1 }}
                    className="flex items-center justify-center bg-orange-400 text-sm font-semibold text-white"
                  >
                    {category.removed}
                  </motion.div>

                </div>
              </div>
            ))}

            <div className="rounded-xl bg-[#09090b] p-5 text-sm leading-relaxed text-zinc-300">
              Questions about actions occurring during a sound
              showed the highest removal rate (34.93%). Retained
              questions are not guaranteed to require audio; they
              simply passed this particular shortcut filter.
            </div>

          </div>
        </div>
      </section>

      <ResearchSections />
      <MediaExplorer />
      <ModalityComparison />
      <TrainingExperiments />
      <References />

      <footer className="border-t border-zinc-800 bg-[#18181b] px-6 py-10 text-center text-sm text-zinc-400">
        NYU Courant · Computer Vision · Fall 2026
      </footer>

    </main>
  );
}