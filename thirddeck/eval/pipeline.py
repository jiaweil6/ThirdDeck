"""Evaluation pipeline for ThirdDeck experiment folders."""

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from thirddeck.audio import load_audio, save_wav
from thirddeck.data.clips import SAMPLE_RATE
from thirddeck.eval.metrics import (
    beat_f_measure,
    dropout,
    key_accuracy,
    key_identity,
    realism_membership,
    target_beat_times,
)

RUN_COLUMNS = {"clip_id", "seed", "gap_start", "gap_end", "wav"}
REFERENCE_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}
SCORE_COLUMNS = [
    "method", "clip_id", "seed", "dropout", "beat_f1", "key_accuracy",
    "key_bars_correct", "key_bars_total", "realism_score",
]
SUMMARY_COLUMNS = [
    "method", "transitions", "dropout_rate", "beat_f1", "key_accuracy",
    "realism_score", "fad_inf",
]


def _read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def _read_method(method_dir, experiment_dir):
    runs_path = method_dir / "runs.csv"
    runs = _read_csv(runs_path)
    if not runs:
        raise ValueError(f"{runs_path} has no run rows")
    missing = RUN_COLUMNS - set(runs[0])
    if missing:
        raise ValueError(f"{runs_path} is missing columns: {', '.join(sorted(missing))}")

    clips_path = method_dir / "clips.csv"
    clip_rows = _read_csv(clips_path)
    clips = {row["clip_id"]: row for row in clip_rows}
    if len(clips) != len(clip_rows):
        raise ValueError(f"{clips_path} has duplicate clip_id values")

    settings_path = method_dir / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8")) if settings_path.exists() else {}
    seen = set()
    parsed_runs = []
    for run in runs:
        identity = (run["clip_id"], run["seed"])
        if identity in seen:
            raise ValueError(f"{runs_path} contains duplicate run {identity}")
        seen.add(identity)
        if run["clip_id"] not in clips:
            raise ValueError(f"{runs_path} refers to unknown clip_id {run['clip_id']!r}")

        audio_path = Path(run["wav"])
        if not audio_path.is_absolute():
            audio_path = experiment_dir / audio_path
        start, end = int(run["gap_start"]), int(run["gap_end"])
        if start < 0 or end <= start:
            raise ValueError(f"invalid gap [{start}, {end}) in {audio_path}")
        clip = clips[run["clip_id"]]
        bpm_a, bpm_b = float(clip["bpm_a"]), float(clip["bpm_b"])
        constant_bpm = False
        if "bpm_a_madmom" in run and run["bpm_a_madmom"]:
            bpm_a = bpm_b = float(run["bpm_a_madmom"])
            constant_bpm = True
        n_beats = int(settings.get("gap_beats", 32))
        gap_sec = (end - start) / SAMPLE_RATE
        # B1 snaps its own cues to downbeats, so its gap isn't exactly n_beats long; only check our clips
        expected_beats = (bpm_a + bpm_b) * gap_sec / 120
        if not constant_bpm and abs(expected_beats - n_beats) > 0.25:
            raise ValueError(
                f"{audio_path} gap spans about {expected_beats:.2f} target beats, expected {n_beats}; "
                "check the run gap and tempo metadata"
            )
        parsed_runs.append({
            "run": run,
            "clip": clip,
            "audio_path": audio_path,
            "gap_start": start,
            "gap_end": end,
            "bpm_a": bpm_a,
            "bpm_b": bpm_b,
            "constant_bpm": constant_bpm,
            "n_beats": n_beats,
        })
    return parsed_runs


def _load_madmom():
    try:
        from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor
    except ImportError as error:
        raise RuntimeError(
            "madmom is required for beat accuracy; install it using scripts/setup_b1.sh"
        ) from error
    return RNNBeatProcessor(), DBNBeatTrackingProcessor(fps=100)


def _madmom_beats(audio, processors):
    rnn, dbn = processors
    mono = np.mean(audio, axis=0).astype(np.float32)
    return np.asarray(dbn(rnn(mono)), dtype=np.float64)


def _load_essentia():
    try:
        import essentia.standard as standard
    except ImportError as error:
        raise RuntimeError("essentia is required for key accuracy; install the evaluation dependencies") from error
    return standard


def _estimate_key(audio, standard):
    mono = np.mean(audio, axis=0).astype(np.float32)
    if mono.size == 0:
        raise ValueError("cannot estimate a key from an empty audio segment")
    tonic, scale, _ = standard.KeyExtractor()(mono)
    return key_identity(tonic, scale)


def _context_key(audio, start, end, side, row, standard, context_sec):
    key_name = row.get(f"key_{side}", "").strip()
    key_scale = row.get(f"key_{side}_scale", "").strip()
    if key_name:
        if key_scale:
            return key_identity(key_name, key_scale)
        return key_identity(key_name)

    if side == "a":
        context = audio[:, max(0, start - int(context_sec * SAMPLE_RATE)):start]
    else:
        context = audio[:, end:min(audio.shape[1], end + int(context_sec * SAMPLE_RATE))]
    if context.shape[1] < SAMPLE_RATE:
        raise ValueError(f"not enough {side.upper()} context to estimate its key")
    return _estimate_key(context, standard)


def _key_targets(item, standard, context_sec):
    n_beats = item["n_beats"]
    if n_beats % 4:
        raise ValueError(f"key accuracy assumes 4/4 bars; {n_beats} beats is not divisible by four")
    key_a = _context_key(item["audio"], item["gap_start"], item["gap_end"], "a",
                         item["clip"], standard, context_sec)
    key_b = _context_key(item["audio"], item["gap_start"], item["gap_end"], "b",
                         item["clip"], standard, context_sec)
    n_bars = n_beats // 4
    return [key_a if bar < n_bars / 2 else key_b for bar in range(n_bars)]


def _key_bar_scores(item, standard, target_keys):
    gap = item["gap"]
    row = item["clip"]
    n_beats = item["n_beats"]
    if n_beats % 4:
        raise ValueError(f"key accuracy assumes 4/4 bars; {n_beats} beats is not divisible by four")
    boundaries = target_beat_times(
        gap.shape[1] / SAMPLE_RATE, item["bpm_a"], item["bpm_b"], n_beats + 1,
        constant_bpm=item["constant_bpm"],
    )
    boundaries[-1] = gap.shape[1] / SAMPLE_RATE
    boundaries = np.clip(boundaries, 0.0, gap.shape[1] / SAMPLE_RATE)

    predictions = []
    n_bars = n_beats // 4
    for bar in range(n_bars):
        start = int(round(boundaries[bar * 4] * SAMPLE_RATE))
        end = int(round(boundaries[(bar + 1) * 4] * SAMPLE_RATE))
        if end <= start:
            raise ValueError(f"empty audio for bar {bar} of transition {row['clip_id']}")
        predictions.append(_estimate_key(gap[:, start:end], standard))
    return key_accuracy(predictions, target_keys)


class _PaSSTEmbeddings:
    def __init__(self):
        try:
            import torch
            from hear21passt.base import get_basic_model
        except ImportError as error:
            raise RuntimeError(
                "hear21passt and PyTorch are required for realism; install the evaluation dependencies"
            ) from error
        self.torch = torch
        self.model = get_basic_model(mode="embed_only").eval()

    def __call__(self, audio):
        mono = np.mean(audio, axis=0).astype(np.float32)
        mono = resample_poly(mono, 320, 441)
        tensor = self.torch.from_numpy(np.ascontiguousarray(mono)).unsqueeze(0)
        with self.torch.no_grad():
            embedding = self.model.get_scene_embeddings(tensor)
        return embedding.detach().cpu().numpy().reshape(-1).astype(np.float32)


def _fad_inf(reference_dir, evaluation_dir, model, workers):
    executable = shutil.which("fadtk")
    if executable is None:
        raise RuntimeError("fadtk is required for FAD-inf; install the evaluation dependencies")
    with tempfile.TemporaryDirectory(prefix="thirddeck-fad-") as temp_dir:
        result_csv = Path(temp_dir) / "fad.csv"
        command = [
            executable, model, str(reference_dir), str(evaluation_dir), str(result_csv),
            "--inf", "--workers", str(workers),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(
                f"fadtk failed with exit code {result.returncode}:\n{result.stdout}\n{result.stderr}"
            )
        embedding_dir = evaluation_dir / "embeddings" / model
        embedding_files = sorted(embedding_dir.glob("*.npy"))
        frame_count = sum(np.load(path, mmap_mode="r").shape[0] for path in embedding_files)
        if frame_count < 500:
            raise ValueError(
                f"fadtk FAD-inf needs at least 500 LAION-CLAP embedding frames; "
                f"{evaluation_dir} produced {frame_count}. Add more generated transitions."
            )
        rows = _read_csv(result_csv) if result_csv.exists() else []
        if len(rows) != 1 or "score" not in rows[0]:
            raise RuntimeError(
                f"could not read one FAD-inf score from {result_csv}:\n{result.stdout}\n{result.stderr}"
            )
        return float(rows[0]["score"])


def _csv_write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _reference_files(reference_dir):
    files = sorted(path for path in reference_dir.rglob("*")
                   if path.is_file() and path.suffix.lower() in REFERENCE_EXTENSIONS)
    if not files:
        raise ValueError(f"{reference_dir} has no supported reference audio files")
    return files


def evaluate(experiment_dir, reference_dir, fad_model="clap-laion-music", neighbors=3,
             beat_tolerance_ms=70.0, dropout_frame_ms=10.0, fad_workers=1, key_context_sec=12.0):
    if neighbors < 1 or beat_tolerance_ms <= 0 or dropout_frame_ms <= 0 or fad_workers < 1 or key_context_sec <= 0:
        raise ValueError("neighbors, metric durations, worker count, and key context must be positive")
    experiment_dir = Path(experiment_dir).resolve()
    reference_dir = Path(reference_dir).resolve()
    if not experiment_dir.is_dir() or not reference_dir.is_dir():
        raise ValueError("experiment and reference paths must both be directories")
    reference_files = _reference_files(reference_dir)

    methods = []
    for runs_path in sorted(experiment_dir.glob("*/runs.csv")):
        methods.append((runs_path.parent.name, _read_method(runs_path.parent, experiment_dir)))
    if not methods:
        raise ValueError(f"{experiment_dir} contains no method */runs.csv files")

    beat_processors = _load_madmom()
    key_processor = _load_essentia()
    embed = _PaSSTEmbeddings()

    with tempfile.TemporaryDirectory(prefix="thirddeck-eval-") as temp_dir:
        temp_root = Path(temp_dir)
        staged_reference = temp_root / "reference"
        staged_reference.mkdir()
        reference_embeddings = []
        for index, path in enumerate(reference_files):
            audio = load_audio(path)
            save_wav(staged_reference / f"reference_{index:06d}.wav", audio)
            reference_embeddings.append(embed(audio))
        reference_embeddings = np.stack(reference_embeddings)

        score_rows, summary_rows = [], []
        for method, items in methods:
            staged_method = temp_root / method
            staged_method.mkdir()
            method_scores = []
            generated_embeddings = []
            key_cache = {}
            for index, metadata in enumerate(items):
                run, clip = metadata["run"], metadata["clip"]
                audio = load_audio(metadata["audio_path"])
                if metadata["gap_end"] > audio.shape[1]:
                    raise ValueError(f"invalid gap [{metadata['gap_start']}, {metadata['gap_end']}) "
                                     f"in {metadata['audio_path']}")
                gap = audio[:, metadata["gap_start"]:metadata["gap_end"]]
                item = {**metadata, "audio": audio, "gap": gap}
                predicted_beats = _madmom_beats(gap, beat_processors)
                target_beats = target_beat_times(
                    gap.shape[1] / SAMPLE_RATE, metadata["bpm_a"], metadata["bpm_b"], metadata["n_beats"],
                    constant_bpm=metadata["constant_bpm"],
                )
                target_beats = target_beats[target_beats < gap.shape[1] / SAMPLE_RATE]   # B1 gaps can be short
                beat_score = beat_f_measure(predicted_beats, target_beats, beat_tolerance_ms / 1000)
                cache_key = (method, run["clip_id"])
                if cache_key not in key_cache:
                    key_cache[cache_key] = _key_targets(item, key_processor, key_context_sec)
                correct_bars, total_bars = _key_bar_scores(item, key_processor, key_cache[cache_key])
                embedding = embed(gap)
                staged_path = staged_method / f"sample_{index:06d}.wav"
                save_wav(staged_path, gap)
                generated_embeddings.append(embedding)
                method_scores.append({
                    "method": method,
                    "clip_id": run["clip_id"],
                    "seed": run["seed"],
                    "dropout": int(dropout(
                        gap, SAMPLE_RATE, minimum_sec=0.5, frame_sec=dropout_frame_ms / 1000
                    )),
                    "beat_f1": round(beat_score, 6),
                    "key_accuracy": round(correct_bars / total_bars, 6),
                    "key_bars_correct": correct_bars,
                    "key_bars_total": total_bars,
                    "realism_score": None,
                })

            generated_embeddings = np.stack(generated_embeddings)
            memberships = realism_membership(generated_embeddings, reference_embeddings, k=neighbors)
            for row, membership in zip(method_scores, memberships):
                row["realism_score"] = int(membership)
            fad_score = _fad_inf(staged_reference, staged_method, fad_model, fad_workers)
            score_rows.extend(method_scores)
            summary_rows.append({
                "method": method,
                "transitions": len(method_scores),
                "dropout_rate": round(float(np.mean([row["dropout"] for row in method_scores])), 6),
                "beat_f1": round(float(np.mean([row["beat_f1"] for row in method_scores])), 6),
                "key_accuracy": round(float(np.mean([row["key_accuracy"] for row in method_scores])), 6),
                "realism_score": round(float(np.mean(memberships)), 6),
                "fad_inf": round(fad_score, 6),
            })

    _csv_write(experiment_dir / "evaluation_scores.csv", SCORE_COLUMNS, score_rows)
    _csv_write(experiment_dir / "evaluation_summary.csv", SUMMARY_COLUMNS, summary_rows)
    settings = {
        "reference": str(reference_dir),
        "reference_transitions": len(reference_files),
        "fad": "FAD-inf via fadtk",
        "fad_model": fad_model,
        "realism": "Kynkaanniemi precision in PaSST scene-embedding space; k=nearest real neighbors",
        "realism_k": neighbors,
        "beat_tracker": "madmom RNNBeatProcessor + DBNBeatTrackingProcessor",
        "beat_tolerance_ms": beat_tolerance_ms,
        "target_pulse": "32 beats from the A-tempo start; linearly ramp A-to-B for standard outputs, constant A-tempo for B1",
        "key_tracker": "Essentia KeyExtractor per 4/4 bar; target switches A-to-B at the midpoint",
        "key_context_sec": key_context_sec,
        "dropout_threshold_dbfs": -45.0,
        "dropout_minimum_sec": 0.5,
        "dropout_frame_ms": dropout_frame_ms,
    }
    (experiment_dir / "evaluation_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return score_rows, summary_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score generated transition gaps and compare them to held-out djmix gaps.")
    parser.add_argument("experiment", help="experiment folder passed as --out to the run scripts")
    parser.add_argument("--reference", required=True, help="directory containing held-out djmix G-only audio files")
    parser.add_argument("--fad-model", default="clap-laion-music",
                        choices=["clap-laion-music", "clap-laion-audio"], help="LAION-CLAP model used by fadtk")
    parser.add_argument("--neighbors", type=int, default=3, help="k for the Kynkaanniemi realism precision score")
    parser.add_argument("--beat-tolerance-ms", type=float, default=70.0)
    parser.add_argument("--dropout-frame-ms", type=float, default=10.0)
    parser.add_argument("--fad-workers", type=int, default=1)
    parser.add_argument("--key-context-sec", type=float, default=12.0)
    args = parser.parse_args(argv)
    if args.neighbors < 1 or args.beat_tolerance_ms <= 0 or args.dropout_frame_ms <= 0:
        parser.error("neighbors, beat tolerance, and dropout frame duration must be positive")
    _, summary = evaluate(
        args.experiment, args.reference, args.fad_model, args.neighbors, args.beat_tolerance_ms,
        args.dropout_frame_ms, args.fad_workers, args.key_context_sec,
    )
    print(f"saved {Path(args.experiment) / 'evaluation_scores.csv'}")
    print(f"saved {Path(args.experiment) / 'evaluation_summary.csv'}")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
