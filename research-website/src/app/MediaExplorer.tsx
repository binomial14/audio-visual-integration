"use client";

import { useRef, useState } from "react";
import Image from "next/image";
import mediaData from "../data/media-examples.json";

type Mode = "av" | "visual" | "audio";

type Media = {
  id: string;
  dataset: string;
  title: string;
  url: string;
  kind: "video" | "gif" | "image";
};

const items = mediaData as Media[];

const buttonClass =
  "rounded-xl border border-zinc-700 px-4 py-2 text-sm font-medium transition hover:bg-zinc-800";

const activeClass =
  "rounded-xl border border-violet-500 bg-violet-600 px-4 py-2 text-sm font-medium text-white transition";

function Player({ media }: { media: Media }) {
  const video = useRef<HTMLVideoElement>(null);

  const isUnityOverview =
    media.url === "/examples/Unity/overview.mp4";

  const [mode, setMode] = useState<Mode>(
    isUnityOverview ? "visual" : "av"
  );

  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [loop, setLoop] = useState(false);

  async function togglePlay() {
    if (!video.current) return;

    if (video.current.paused) {
      try {
        await video.current.play();
      } catch {
        setPlaying(false);
      }
    } else {
      video.current.pause();
    }
  }

  function replay() {
    if (!video.current) return;
    video.current.currentTime = 0;
    void video.current.play().catch(() => setPlaying(false));
  }

  function changeSpeed(value: number) {
    setSpeed(value);
    if (video.current) {
      video.current.playbackRate = value;
    }
  }

  if (media.kind !== "video") {
    return (
      <div className="relative aspect-video overflow-hidden rounded-2xl bg-black">
        <Image
          src={media.url}
          alt={media.title}
          fill
          unoptimized
          className="object-contain"
        />
      </div>
    );
  }

  return (
    <div className="space-y-5">

      <div className="flex flex-wrap gap-2">
        {([
          ["av", "Audio + Visual"],
          ["visual", "Visual Only"],
          ["audio", "Audio Only"]
        ] as const).map(([value, label]) => (
          <button
            key={value}
            disabled={isUnityOverview && value !== "visual"}
            onClick={() => setMode(value)}
            className={
              (mode === value ? activeClass : buttonClass) +
              " disabled:cursor-not-allowed disabled:opacity-30"
            }
          >
            {label}
          </button>
        ))}
      </div>

      <div className="relative overflow-hidden rounded-2xl border border-zinc-800 bg-black">

        <video
          ref={video}
          src={media.url}
          muted={mode === "visual"}
          playsInline
          loop={loop}
          preload="metadata"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
          onLoadedMetadata={(e) =>
            setDuration(e.currentTarget.duration)
          }
          onTimeUpdate={(e) =>
            setCurrentTime(e.currentTarget.currentTime)
          }
          className={
            "aspect-video w-full object-contain " +
            (mode === "audio" ? "opacity-0" : "")
          }
        />

        {mode === "audio" && (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
            <div className="mb-6 flex h-20 items-center gap-2">
              {Array.from({ length: 18 }, (_, i) => (
                <span
                  key={i}
                  className={
                    "w-1.5 rounded-full bg-orange-400 " +
                    (playing ? "animate-pulse" : "")
                  }
                  style={{
                    height: `${20 + Math.sin(i * 1.7) ** 2 * 55}px`,
                    animationDelay: `${i * 80}ms`
                  }}
                />
              ))}
            </div>

            <p className="text-xl font-semibold text-white">
              Audio Only
            </p>

            <p className="mt-2 text-sm text-zinc-400">
              Visual information is hidden.
            </p>
          </div>
        )}
      </div>

      <input
        aria-label="Video progress"
        type="range"
        min={0}
        max={duration || 1}
        step={0.05}
        value={Math.min(currentTime, duration || 1)}
        onChange={(e) => {
          const t = Number(e.target.value);
          if (video.current) video.current.currentTime = t;
          setCurrentTime(t);
        }}
        className="w-full accent-violet-500"
      />

      <div className="flex flex-wrap items-center gap-3">

        <button
          onClick={togglePlay}
          className={activeClass}
        >
          {playing ? "Pause" : "Play"}
        </button>

        <button
          onClick={replay}
          className={buttonClass}
        >
          Replay
        </button>

        <button
          onClick={() => setLoop(!loop)}
          className={loop ? activeClass : buttonClass}
        >
          Loop {loop ? "On" : "Off"}
        </button>

        <select
          aria-label="Playback speed"
          value={speed}
          onChange={(e) =>
            changeSpeed(Number(e.target.value))
          }
          className="rounded-xl border border-zinc-700 bg-zinc-900 px-3 py-2"
        >
          {[0.5, 1, 1.5, 2].map((s) => (
            <option key={s} value={s}>
              {s}x
            </option>
          ))}
        </select>

        <span className="ml-auto text-sm tabular-nums text-zinc-400">
          {currentTime.toFixed(1)}s / {duration.toFixed(1)}s
        </span>

      </div>

      {isUnityOverview && (
        <p className="text-sm text-zinc-500">
          This overview clip contains no audio track.
        </p>
      )}

    </div>
  );
}

function TemporalChallenge() {
  const [timing, setTiming] = useState("before");
  const [answer, setAnswer] = useState("");
  const [submitted, setSubmitted] = useState(false);

  const question = {
    before: "right before",
    during: "during",
    after: "right after"
  }[timing];

  return (
    <div className="mt-6 space-y-5 rounded-2xl border border-violet-500/20 bg-violet-500/5 p-6">

      <h3 className="text-xl font-semibold">
        Try It Yourself
      </h3>

      <div className="flex flex-wrap gap-2">
        {["before", "during", "after"].map((t) => (
          <button
            key={t}
            onClick={() => {
              setTiming(t);
              setAnswer("");
              setSubmitted(false);
            }}
            className={
              (timing === t ? activeClass : buttonClass) +
              " capitalize"
            }
          >
            {t}
          </button>
        ))}
      </div>

      <p className="text-lg leading-relaxed text-zinc-200">
        A &quot;pour&quot; sound is heard once in this clip.
        What does the person wearing the camera do {question} that sound?
      </p>

      <textarea
        value={answer}
        onChange={(e) => {
          setAnswer(e.target.value);
          setSubmitted(false);
        }}
        placeholder="Describe what you observed..."
        className="min-h-24 w-full rounded-xl border border-zinc-700 bg-black/30 p-4 text-white outline-none focus:border-violet-500"
      />

      <div className="flex flex-wrap gap-3">
        <button
          disabled={!answer.trim()}
          onClick={() => setSubmitted(true)}
          className={activeClass + " disabled:opacity-40"}
        >
          Record Answer
        </button>

        <button
          onClick={() => {
            setAnswer("");
            setSubmitted(false);
          }}
          className={buttonClass}
        >
          Reset
        </button>
      </div>

      {submitted && (
        <div className="rounded-xl border border-zinc-700 bg-zinc-900 p-4">
          <p className="mb-2 text-sm text-violet-400">
            Your observation
          </p>
          <p>{answer}</p>
          <p className="mt-3 text-xs text-zinc-400">
            This demonstration is not scored because the original
            answer options and ground truth have not been provided.
            Try another modality and compare your observations.
          </p>
        </div>
      )}

    </div>
  );
}

export default function MediaExplorer() {
  const datasets = [...new Set(items.map((m) => m.dataset))];

  const [dataset, setDataset] = useState(datasets[0] || "");
  const [index, setIndex] = useState(0);

  const filtered = items.filter((m) => m.dataset === dataset);
  const media = filtered[index];

  return (
    <section
      id="examples"
      className="scroll-mt-24 bg-zinc-950 px-6 py-24 text-zinc-100"
    >
      <div className="mx-auto max-w-7xl">

        <h2 className="text-4xl font-bold tracking-tight md:text-5xl">
          Interactive Dataset Explorer
        </h2>

        <p className="mt-4 max-w-3xl text-lg leading-relaxed text-zinc-400">
          Explore actual research examples and investigate how
          audio and visual information contribute to reasoning.
        </p>

        <div className="my-8 flex flex-wrap gap-3">
          {datasets.map((d) => (
            <button
              key={d}
              onClick={() => {
                setDataset(d);
                setIndex(0);
              }}
              className={dataset === d ? activeClass : buttonClass}
            >
              {d}
            </button>
          ))}
        </div>

        {media ? (
          <div className="rounded-3xl border border-zinc-800 bg-zinc-900 p-5 md:p-8">

            <div className="mb-6 flex flex-wrap items-center justify-between gap-4">

              <div>
                <p className="mb-1 text-sm text-violet-400">
                  {dataset}
                </p>

                <h3 className="text-2xl font-semibold capitalize">
                  {media.title}
                </h3>
              </div>

              <div className="flex items-center gap-3">

                <button
                  onClick={() => setIndex((index - 1 + filtered.length) % filtered.length)}
                  disabled={filtered.length < 2}
                  className={buttonClass + " disabled:opacity-30"}
                >
                  Previous
                </button>

                <span className="text-sm text-zinc-400">
                  {index + 1} / {filtered.length}
                </span>

                <button
                  onClick={() => setIndex((index + 1) % filtered.length)}
                  disabled={filtered.length < 2}
                  className={buttonClass + " disabled:opacity-30"}
                >
                  Next
                </button>

              </div>
            </div>

            <Player key={"player-" + media.id} media={media} />

            {media.url === "/examples/EPIC-KITCHENS/pour-sound.mp4" && (
              <TemporalChallenge key={"challenge-" + media.id} />
            )}

            {media.url === "/examples/Unity/overview.mp4" && (
              <div className="mt-8 rounded-2xl border border-zinc-800 bg-black/30 p-6">
                <h3 className="mb-3 text-xl font-semibold">
                  Controlled Synthetic Environment
                </h3>
                <p className="leading-relaxed text-zinc-400">
                  Unity-generated scenes allow us to control visual
                  events and their corresponding sounds. This helps
                  isolate the ability to integrate information across
                  modalities under controlled conditions.
                </p>
              </div>
            )}

          </div>
        ) : (
          <p className="text-zinc-500">
            No media examples available.
          </p>
        )}

      </div>
    </section>
  );
}
