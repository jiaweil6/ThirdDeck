// Plays one song pair under every method on a shared timeline: A | G | B regions, the 32 target beats, and the key
// each half of G should be in. Switching methods keeps the playback position, so G can be compared directly.
import { Fragment, memo, useCallback, useEffect, useRef, useState } from "react";
import type { KeyboardEvent, MouseEvent } from "react";
import data from "../data/demo.json";

type Lane = { id: string; file: string; duration: number; beat_f1: number; key_acc: number; dropout: number; peaks: number[] };
type Song = { artist: string; title: string; id: string; bpm: number; key: string };
type Example = {
  id: string; mode: string; tempo: string; key: string;
  gap: number[]; beats: number[]; a: Song; b: Song; lanes: Lane[];
};
type Method = { id: string; label: string; note: string };

const METHODS = data.methods as Method[];
const EXAMPLES = data.examples as Example[];
const COLOR: Record<string, string> = { b0: "#d9a94f", b2: "#728ab9", stage1: "#50b9ae", final: "#1f7f77" };
const A_COLOR = "#56669e";
const B_COLOR = "#cea2b5";
const BASE = import.meta.env.BASE_URL.replace(/\/$/, "");
const TEMPOS = [
  { id: "near", label: "Tempos close" },
  { id: "far", label: "Tempos far" },
];
const KEYS = [
  { id: "near", label: "Keys close" },
  { id: "far", label: "Keys far" },
];
// the report's two cue modes
const MODES = [
  { id: "full", label: "Full-song mode", note: "A's outro into B after its intro" },
  { id: "party", label: "Party mode", note: "End of A's loudest chorus into B's first chorus" },
];
const INK_SOFT = "rgba(17, 24, 39, 0.26)";

const fmt = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const alpha = (hex: string, a: number) =>
  `rgba(${parseInt(hex.slice(1, 3), 16)}, ${parseInt(hex.slice(3, 5), 16)}, ${parseInt(hex.slice(5, 7), 16)}, ${a})`;

// A and B in neutral ink, G in the method's colour: the part being compared carries the colour
const Waveform = memo(function Waveform({ lane, ex, color, axis }: { lane: Lane; ex: Example; color: string; axis: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const draw = () => {
      const w = canvas.clientWidth, h = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const g = canvas.getContext("2d");
      if (!g) return;
      g.scale(dpr, dpr);
      const x = (t: number) => (t / axis) * w;
      const [g0, g1] = ex.gap;
      g.fillStyle = alpha(color, 0.07);
      g.fillRect(x(g0), 0, x(g1) - x(g0), h);
      ex.beats.forEach((b, i) => {
        const bar = i % 4 === 0, len = bar ? 6 : 3;
        g.fillStyle = bar ? "rgba(17, 24, 39, 0.4)" : "rgba(17, 24, 39, 0.18)";
        g.fillRect(x(b) - 0.5, 0, 1, len);
        g.fillRect(x(b) - 0.5, h - len, 1, len);
      });
      const n = lane.peaks.length, step = x(lane.duration) / n, mid = h / 2;
      lane.peaks.forEach((p, i) => {
        const t = ((i + 0.5) / n) * lane.duration;
        g.fillStyle = t >= g0 && t < g1 ? color : INK_SOFT;
        const half = Math.max(0.75, p * (mid - 8));
        g.fillRect(i * step, mid - half, Math.max(1, step - 0.5), half * 2);
      });
      g.fillStyle = "rgba(17, 24, 39, 0.28)";
      g.fillRect(Math.round(x(g0)), 0, 1, h);
      g.fillRect(Math.round(x(g1)), 0, 1, h);
    };
    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [lane, ex, color, axis]);
  return <canvas ref={ref} className="block h-12 w-full sm:h-14" aria-hidden="true" />;
});

export default function TransitionPlayer() {
  const [tempo, setTempo] = useState("near");
  const [keyDist, setKeyDist] = useState("near");
  const [mode, setMode] = useState("full");
  const [method, setMethod] = useState("final");
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(false);
  const [now, setNow] = useState(0);
  const audios = useRef<Record<string, HTMLAudioElement>>({});
  const loaded = useRef(false);

  const find = (t: string, k: string) => EXAMPLES.find((e) => e.tempo === t && e.key === k && e.mode === mode)!;
  const ex = find(tempo, keyDist);
  const axis = Math.max(...ex.lanes.map((l) => l.duration));
  const [g0, g1] = ex.gap;
  const active = () => audios.current[method];

  // one audio element per method for the current example; nothing downloads until the first interaction
  useEffect(() => {
    const els: Record<string, HTMLAudioElement> = {};
    for (const lane of ex.lanes) {
      const el = new Audio();
      el.preload = "none";
      el.src = `${BASE}/audio/${lane.file}`;
      el.addEventListener("ended", () => setPlaying(false));
      els[lane.id] = el;
    }
    audios.current = els;
    loaded.current = false;
    setNow(0);
    setPlaying(false);
    return () => {
      for (const el of Object.values(els)) {
        el.pause();
        el.removeAttribute("src");
        el.load();
      }
    };
  }, [ex]);

  const loadAll = () => {
    if (loaded.current) return;
    loaded.current = true;
    for (const el of Object.values(audios.current)) {
      el.preload = "auto";
      el.load();
    }
  };

  // move an element to time t, waiting for its metadata if it has none yet
  const seekEl = (el: HTMLAudioElement, t: number) => {
    if (el.readyState >= 1) el.currentTime = t;
    else el.addEventListener("loadedmetadata", () => (el.currentTime = t), { once: true });
  };

  const play = useCallback(() => {
    loadAll();
    active()
      ?.play()
      .then(() => setPlaying(true))
      .catch(() => setPlaying(false));
  }, [method, ex]);

  const pause = useCallback(() => {
    active()?.pause();
    setPlaying(false);
  }, [method, ex]);

  const seek = useCallback(
    (t: number, andPlay = false) => {
      loadAll();
      const el = active();
      if (!el) return;
      const target = Math.min(Math.max(t, 0), axis - 0.05);
      seekEl(el, target);
      setNow(target);
      if (andPlay) play();
    },
    [method, ex, axis, play],
  );

  const switchTo = useCallback(
    (id: string) => {
      if (id === method) return;
      loadAll();
      const cur = active(), next = audios.current[id];
      if (!cur || !next) return;
      const t = cur.currentTime, wasPlaying = !cur.paused;
      cur.pause();
      seekEl(next, t);
      setMethod(id);
      if (wasPlaying)
        next
          .play()
          .then(() => setPlaying(true))
          .catch(() => setPlaying(false));
    },
    [method, ex],
  );

  // playhead, readout and the G loop follow the active element while it plays
  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    const tick = () => {
      const el = active();
      if (el) {
        if (loop && el.currentTime >= g1) el.currentTime = g0;
        setNow(el.currentTime);
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, loop, method, ex]);

  const toggleLoop = () => {
    const on = !loop;
    setLoop(on);
    if (on && (now < g0 || now >= g1)) seek(g0, playing);
  };

  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    const tag = (e.target as HTMLElement).tagName;
    if (e.key >= "1" && e.key <= "4") switchTo(METHODS[Number(e.key) - 1].id);
    else if (e.key === "k" || (e.key === " " && tag !== "BUTTON" && tag !== "INPUT")) playing ? pause() : play();
    else if (e.key === "g") seek(g0 - 2, true);
    else if (tag !== "INPUT" && e.key === "ArrowRight") seek(now + 5);
    else if (tag !== "INPUT" && e.key === "ArrowLeft") seek(now - 5);
    else return;
    e.preventDefault();
  };

  const onLaneTap = (e: MouseEvent<HTMLDivElement>, id: string) => {
    if (id !== method) return switchTo(id);
    const box = e.currentTarget.getBoundingClientRect();
    seek(((e.clientX - box.left) / box.width) * axis);
  };

  const beatIndex = ex.beats.filter((b) => b <= now).length;
  const inG = now >= g0 && now < g1;
  const pct = (t: number) => `${(t / axis) * 100}%`;
  const activeMethod = METHODS.find((m) => m.id === method)!;

  const playButton = (size: string) => (
    <button
      onClick={() => (playing ? pause() : play())}
      className={`flex ${size} shrink-0 items-center justify-center rounded-full bg-[var(--td-accent)] text-white transition-colors duration-150 hover:bg-[var(--td-accent-hover)] active:scale-[0.97]`}
      aria-label={playing ? "Pause" : "Play"}
    >
      {playing ? (
        <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="2" width="3.5" height="12" rx="1" fill="currentColor" /><rect x="9.5" y="2" width="3.5" height="12" rx="1" fill="currentColor" /></svg>
      ) : (
        <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 2.6v10.8a.6.6 0 0 0 .9.5l8.6-5.4a.6.6 0 0 0 0-1L5.4 2.1a.6.6 0 0 0-.9.5z" fill="currentColor" /></svg>
      )}
    </button>
  );
  const status = (
    <>
      <span
        key={inG ? beatIndex : "x"}
        className={`h-2 w-2 shrink-0 rounded-full ${inG && playing ? "td-pulse" : ""}`}
        style={{ background: inG ? COLOR[method] : "rgba(17, 24, 39, 0.3)" }}
        aria-hidden="true"
      />
      {now < g0 && (
        <span className="truncate">
          Song A · <span className="font-mono-td">{fmt(g0 - now)}</span> to the transition
        </span>
      )}
      {inG && (
        <span className="truncate">
          <span className="text-[var(--td-text)]">Transition</span> · beat{" "}
          <span className="font-mono-td text-[var(--td-text)]">{String(Math.max(beatIndex, 1)).padStart(2, "0")}/32</span> · target{" "}
          <span className="text-[var(--td-text)]">{beatIndex <= 16 ? ex.a.key : ex.b.key}</span>
        </span>
      )}
      {now >= g1 && <span className="truncate">Song B · {ex.b.title}</span>}
    </>
  );
  const toggleClass = (on: boolean) =>
    `inline-flex items-center gap-2 rounded-lg border px-3 text-sm whitespace-nowrap transition-colors duration-150 active:scale-[0.98] ${
      on ? "border-[rgba(17,24,39,0.3)] bg-[var(--td-raised)] text-[var(--td-text)]" : "border-[var(--td-hairline)] text-[var(--td-text)] hover:border-[rgba(17,24,39,0.18)]"
    }`;
  const loopDot = <span className={`h-1.5 w-1.5 rounded-full ${loop ? "bg-[var(--td-accent)]" : "bg-[rgba(17,24,39,0.2)]"}`} aria-hidden="true" />;

  return (
    <div
      className="not-prose rounded-2xl border border-[var(--td-hairline)] bg-white shadow-[0_8px_24px_rgba(17,24,39,0.06)] outline-none focus-visible:ring-2 focus-visible:ring-[var(--td-accent)]"
      tabIndex={0}
      onKeyDown={onKey}
      aria-label="Transition player. Keys: K or space play and pause, 1 to 4 switch method, G jumps to the transition, arrows seek."
    >
      {/* which song pair: the test grid, tempos by keys */}
      <div className="grid gap-4 p-4 sm:grid-cols-[1fr_auto] sm:gap-8 sm:p-6">
        <div className="grid grid-cols-[auto_1fr_1fr] gap-2" role="group" aria-label="Song pair">
          <span />
          {KEYS.map((k) => (
            <span key={k.id} className="px-1 text-xs text-[var(--td-muted)]">{k.label}</span>
          ))}
          {TEMPOS.map((t) => (
            <Fragment key={t.id}>
              <span className="w-12 self-center pr-1 text-xs leading-4 text-[var(--td-muted)] sm:w-auto sm:pr-2">{t.label}</span>
              {KEYS.map((k) => {
                const e = find(t.id, k.id);
                const on = t.id === tempo && k.id === keyDist;
                return (
                  <button
                    key={k.id}
                    onClick={() => {
                      setTempo(t.id);
                      setKeyDist(k.id);
                    }}
                    aria-pressed={on}
                    aria-label={`${t.label}, ${k.label.toLowerCase()}: ${e.a.title} into ${e.b.title}`}
                    className={`min-w-0 rounded-lg border px-2.5 py-1.5 text-left text-[13px] transition-colors duration-150 sm:px-3 sm:py-2 sm:text-sm ${
                      on
                        ? "border-[rgba(17,24,39,0.3)] bg-[var(--td-raised)] text-[var(--td-text)]"
                        : "border-[var(--td-hairline)] text-[var(--td-text-2)] hover:border-[rgba(17,24,39,0.18)] hover:text-[var(--td-text)]"
                    }`}
                  >
                    <span className="block truncate">{e.a.title}</span>
                    <span className="block truncate text-[var(--td-muted)]">→ {e.b.title}</span>
                  </button>
                );
              })}
            </Fragment>
          ))}
        </div>
        <div className="sm:w-60">
          <span className="block px-1 text-xs text-[var(--td-muted)]">Cue mode</span>
          <div className="mt-2 flex rounded-[10px] bg-[var(--td-raised)] p-1" role="group" aria-label="Cue mode">
            {MODES.map((m) => (
              <button
                key={m.id}
                onClick={() => setMode(m.id)}
                aria-pressed={m.id === mode}
                className={`h-8 flex-1 rounded-md px-3 text-sm whitespace-nowrap transition-colors duration-150 ${
                  m.id === mode ? "bg-white font-medium text-[var(--td-text)] shadow-[0_1px_2px_rgba(17,24,39,0.08)]" : "text-[var(--td-text-2)] hover:text-[var(--td-text)]"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <p className="mt-2 px-1 text-xs leading-4 text-[var(--td-muted)]">{MODES.find((m) => m.id === mode)!.note}</p>
        </div>
      </div>

      <div className="border-t border-[var(--td-hairline)] p-4 sm:p-6">
        {/* transport and where we are; on phones this lives in the sticky bar at the bottom */}
        <div className="hidden flex-wrap items-center gap-x-2 gap-y-3 sm:flex">
          {playButton("h-10 w-10")}
          <span className="font-mono-td min-w-28 pl-1 text-sm whitespace-nowrap text-[var(--td-text-2)]">
            {fmt(now)} / {fmt(axis)}
          </span>
          <button onClick={() => seek(g0 - 2, true)} className={`h-8 ${toggleClass(false)}`}>
            Jump to transition
          </button>
          <button onClick={toggleLoop} aria-pressed={loop} className={`h-8 ${toggleClass(loop)}`}>
            {loopDot}
            Loop the transition
          </button>
          <p className="flex min-w-0 basis-full items-center gap-2 text-sm text-[var(--td-text-2)] lg:ml-auto lg:basis-auto" aria-live="off">
            {status}
          </p>
        </div>

        {/* the timeline: song labels, one lane per method, the key target, the axis */}
        <div className="grid gap-x-4 sm:mt-6 sm:grid-cols-[12rem_1fr]">
          <div className="hidden sm:block" />
          <div className="relative mb-2 h-5 text-xs leading-4 sm:h-9">
            <div className="absolute top-0 left-0 min-w-0 pr-2" style={{ width: pct(g0) }}>
              <div className="truncate text-[var(--td-text)]">
                <span className="font-mono-td" style={{ color: A_COLOR }}>A</span> {ex.a.title}
              </div>
              <div className="font-mono-td hidden truncate text-[var(--td-muted)] sm:block">
                {ex.a.bpm} BPM · {ex.a.key}
              </div>
            </div>
            <div className="absolute top-0 truncate px-2 text-center text-[var(--td-text)]" style={{ left: pct(g0), width: pct(g1 - g0) }}>
              <span className="font-mono-td">G</span> 32 beats
            </div>
            <div className="absolute top-0 right-0 min-w-0 pl-2 text-right" style={{ left: pct(g1) }}>
              <div className="truncate text-[var(--td-text)]">
                <span className="font-mono-td" style={{ color: "#a5718a" }}>B</span> {ex.b.title}
              </div>
              <div className="font-mono-td hidden truncate text-[var(--td-muted)] sm:block">
                {ex.b.bpm} BPM · {ex.b.key}
              </div>
            </div>
          </div>

          {METHODS.map((m) => {
            const lane = ex.lanes.find((l) => l.id === m.id)!;
            const on = m.id === method;
            return (
              <Fragment key={m.id}>
                <button
                  onClick={() => switchTo(m.id)}
                  aria-pressed={on}
                  className={`mt-3 flex w-full items-baseline justify-between gap-3 text-left transition-colors duration-150 sm:mt-0 sm:block sm:self-center sm:py-1 ${
                    on ? "text-[var(--td-text)]" : "text-[var(--td-text-2)] hover:text-[var(--td-text)]"
                  }`}
                >
                  <span className="flex items-center gap-2 text-sm">
                    <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: COLOR[m.id] }} aria-hidden="true" />
                    <span className={on ? "font-medium" : ""}>{m.label}</span>
                  </span>
                  <span className="font-mono-td flex shrink-0 gap-3 text-xs whitespace-nowrap text-[var(--td-muted)] sm:mt-1 sm:pl-[18px]">
                    <span className="w-14">F1 {lane.beat_f1.toFixed(2)}</span>
                    <span>key {Math.round(lane.key_acc * 100)}%</span>
                    {lane.dropout ? <span className="text-[#c2410c]">dropout</span> : null}
                  </span>
                </button>
                <div
                  className={`relative mt-1 cursor-pointer overflow-hidden rounded-md bg-[#f6f7f9] transition-opacity duration-150 sm:my-1 ${
                    on ? "ring-1 ring-[rgba(17,24,39,0.16)]" : "opacity-60 hover:opacity-90"
                  }`}
                  onClick={(e) => onLaneTap(e, m.id)}
                  role="presentation"
                >
                  <Waveform lane={lane} ex={ex} color={COLOR[m.id]} axis={axis} />
                  <div className="pointer-events-none absolute inset-y-0 w-px bg-[var(--td-text)]" style={{ left: pct(now) }} />
                </div>
              </Fragment>
            );
          })}

          <span className="mt-3 hidden self-start text-xs leading-4 text-[var(--td-muted)] sm:block">Target key</span>
          <div className="relative mt-3 h-7">
            <div className="absolute top-0 h-1 rounded-l-full" style={{ left: pct(g0), width: `calc(${pct((g1 - g0) / 2)} - 1px)`, background: A_COLOR }} />
            <div className="absolute top-0 h-1 rounded-r-full" style={{ left: pct((g0 + g1) / 2), width: pct((g1 - g0) / 2), background: B_COLOR }} />
            <span className="font-mono-td absolute top-2 -translate-x-1/2 text-[11px] whitespace-nowrap text-[var(--td-text-2)]" style={{ left: pct(g0 + (g1 - g0) / 4) }}>
              {ex.a.key}
            </span>
            <span className="font-mono-td absolute top-2 -translate-x-1/2 text-[11px] whitespace-nowrap text-[var(--td-text-2)]" style={{ left: pct(g0 + (3 * (g1 - g0)) / 4) }}>
              {ex.b.key}
            </span>
          </div>

          <div className="hidden sm:block" />
          <div>
            <input
              type="range"
              min={0}
              max={axis}
              step={0.1}
              value={now}
              onChange={(e) => seek(Number(e.target.value))}
              className="w-full accent-[var(--td-text)]"
              aria-label="Playback position"
            />
            <div className="font-mono-td relative h-4 text-[11px] text-[var(--td-muted)]">
              <span className="absolute left-0">0:00</span>
              <span className="absolute -translate-x-1/2" style={{ left: pct(g0) }}>
                {fmt(g0)}
              </span>
              <span className="absolute -translate-x-1/2" style={{ left: pct(g1) }}>
                {fmt(g1)}
              </span>
              <span className="absolute right-0">{fmt(axis)}</span>
            </div>
          </div>
        </div>
      </div>

      <div className="sticky bottom-0 z-20 border-t border-[var(--td-hairline)] bg-white px-4 pt-2 pb-[max(10px,env(safe-area-inset-bottom))] shadow-[0_-6px_16px_rgba(17,24,39,0.06)] sm:hidden">
        <p className="flex min-w-0 items-center gap-2 text-xs text-[var(--td-text-2)]" aria-live="off">
          {status}
        </p>
        <div className="mt-2 flex items-center gap-2">
          {playButton("h-11 w-11")}
          <span className="font-mono-td text-xs whitespace-nowrap text-[var(--td-text-2)] max-[399px]:hidden">
            {fmt(now)} / {fmt(axis)}
          </span>
          <button onClick={() => seek(g0 - 2, true)} className={`ml-auto h-10 !px-2.5 ${toggleClass(false)}`}>
            Jump to G
          </button>
          <button onClick={toggleLoop} aria-pressed={loop} aria-label="Loop the transition" className={`h-10 !px-2.5 ${toggleClass(loop)}`}>
            {loopDot}
            Loop G
          </button>
        </div>
      </div>

      <div className="flex flex-col gap-2 border-t border-[var(--td-hairline)] px-4 py-4 text-sm sm:flex-row sm:items-baseline sm:justify-between sm:gap-6 sm:px-6">
        <p className="text-[var(--td-text-2)]">
          <span className="font-medium text-[var(--td-text)]">{activeMethod.label}</span> · {activeMethod.note}
        </p>
        <p className="hidden shrink-0 items-center gap-1.5 text-xs text-[var(--td-muted)] sm:flex">
          <kbd className="td-key">1</kbd>–<kbd className="td-key">4</kbd> method
          <kbd className="td-key ml-2">K</kbd> play
          <kbd className="td-key ml-2">G</kbd> jump
        </p>
      </div>
    </div>
  );
}
