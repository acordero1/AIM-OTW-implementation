import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from extract_loudness import extract_loudness
from extract_onset import extract_onset
from extract_pitch import HOP_SIZE_GLOBAL, extract_pitch
from otw import OTW

SR = 44100
SECONDS_PER_FRAME = HOP_SIZE_GLOBAL / SR
SEEDS = [0, 1, 2]
DISTINCT = [60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79]
CACHE_FOLDER = os.path.join(HERE, "cache")
AUDIO_FOLDER = os.path.join(HERE, "audio")


def make_tone(midi, length, detune_cents, vibrato):
    t = np.arange(int(length * SR)) / SR
    freq = 440.0 * 2 ** ((midi - 69 + detune_cents / 100.0) / 12)
    phase = 2 * np.pi * freq * t

    if vibrato:
        phase = phase + 0.35 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3)

    wave = 1.0 * np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase)
    fade_in = np.minimum(1, t / 0.008)
    fade_out = np.clip((length - t) / 0.02, 0, 1)
    return (wave * fade_in * fade_out).astype(np.float32)


def make_audio(notes, lengths, detune, vibrato, noise, rng):
    pieces = []
    starts = []
    now = 0.0

    for midi, length in zip(notes, lengths):
        starts.append(now)
        off_pitch = rng.normal(0, detune) if detune else 0.0
        piece = make_tone(midi, length, off_pitch, vibrato)
        piece[int((length - 0.05) * SR):] = 0.0
        pieces.append(piece)
        now += length

    starts.append(now)

    audio = np.concatenate(pieces)
    audio = 0.5 * audio / np.abs(audio).max()
    if noise:
        audio = audio + rng.normal(0, noise, len(audio))

    return audio.astype(np.float32), np.array(starts)


def make_pair(notes, ref_lengths, live_lengths, detune=10, vibrato=False, noise=0.004, lead_silence=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ref, ref_starts = make_audio(notes, ref_lengths, 0, False, 0.0, rng)
    live, live_starts = make_audio(notes, live_lengths, detune, vibrato, noise, rng)

    if lead_silence > 0:
        silence = np.zeros(int(lead_silence * SR), dtype=np.float32)
        live = np.concatenate([silence, live])
        live_starts = live_starts + lead_silence

    return ref, live, ref_starts, live_starts


def get_files(folder, name, notes, ref_lengths, live_lengths, seed=0, **settings):
    os.makedirs(folder, exist_ok=True)
    ref_path = os.path.join(folder, name + "_ref.wav")
    live_path = os.path.join(folder, name + "_live.wav")
    truth_path = os.path.join(folder, name + "_truth.csv")

    already_made = os.path.exists(ref_path) and os.path.exists(live_path) and os.path.exists(truth_path)
    if not already_made:
        ref, live, ref_starts, live_starts = make_pair(notes, ref_lengths, live_lengths, seed=seed, **settings)
        sf.write(ref_path, ref, SR)
        sf.write(live_path, live, SR)
        with open(truth_path, "w") as f:
            f.write("live_sec,ref_sec\n")
            for live_time, ref_time in zip(live_starts, ref_starts):
                f.write(f"{live_time:.4f},{ref_time:.4f}\n")

    return ref_path, live_path, truth_path


def make_gap_audio(note_length, gap, noise, rng):
    t = np.arange(int(12 * note_length * SR)) / SR
    phase = 2 * np.pi * 329.63 * t
    audio = 0.3 * (np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.2 * np.sin(3 * phase))

    for i in range(1, 13):
        end = int(i * note_length * SR)
        audio[end - int(gap * SR):end] = 0

    audio = audio + rng.normal(0, noise, len(audio))
    return audio.astype(np.float32)


def get_gap_files(gap, slower_by, seed):
    os.makedirs(CACHE_FOLDER, exist_ok=True)
    name = os.path.join(CACHE_FOLDER, f"gap_{int(gap * 1000)}ms_{file_name(str(slower_by))}_seed{seed}")
    ref_path = name + "_ref.wav"
    live_path = name + "_live.wav"
    truth_path = name + "_truth.csv"

    already_made = os.path.exists(ref_path) and os.path.exists(live_path) and os.path.exists(truth_path)
    if not already_made:
        rng = np.random.default_rng(seed)
        sf.write(ref_path, make_gap_audio(0.4, gap, 0, rng), SR)
        sf.write(live_path, make_gap_audio(0.4 * slower_by, gap, 0.004, rng), SR)
        with open(truth_path, "w") as f:
            f.write("live_sec,ref_sec\n")
            for i in range(13):
                f.write(f"{i * 0.4 * slower_by:.4f},{i * 0.4:.4f}\n")

    return ref_path, live_path, truth_path


def run_gap_case(gap, slower_by, label):
    all_errors = []
    for seed in SEEDS:
        live_times, truth, positions = track(*get_gap_files(gap, slower_by, seed))
        all_errors.append(np.abs(positions - truth))
    errors = np.concatenate(all_errors)
    print(f"gap {int(gap * 1000)} ms, {label}")
    print_error("OTW vs truth", errors)
    return errors.mean()


def file_name(text):
    return "".join(ch if ch.isalnum() else "_" for ch in text)


def track(ref_path, live_path, truth_path):
    ref_pitches = extract_pitch(ref_path)
    live_pitches = extract_pitch(live_path)

    live_times = np.arange(len(live_pitches)) * SECONDS_PER_FRAME
    truth_table = np.loadtxt(truth_path, delimiter=",", skiprows=1)
    truth = np.interp(live_times, truth_table[:, 0], truth_table[:, 1])

    # ref_features = np.column_stack((ref_pitches, extract_onset(ref_path)[1]))
    # live_features = np.column_stack((live_pitches, extract_onset(live_path)[1]))

    ref_features = np.column_stack((ref_pitches, extract_loudness(ref_path)))
    live_features = np.column_stack((live_pitches, extract_loudness(live_path)))

    tracker = OTW(ref_features, max_run_count=3, c=100, cost_mode="combined", wait_for_note=True, diagonal_penalty=0.05)
    positions = []
    for features in live_features:
        positions.append(tracker.update(features))
    positions = np.array(positions) * SECONDS_PER_FRAME

    return live_times, truth, positions


def print_error(label, err):
    print(f"{label}: mean={1000 * err.mean()} ms, median={1000 * np.median(err)} ms, max={1000 * err.max()} ms")


def get_errors(name, notes=DISTINCT, note_length=0.5, slower_by=1.15, live_lengths=None, **settings):
    all_errors = []
    for seed in SEEDS:
        ref_lengths = [note_length] * len(notes)
        if live_lengths is None:
            lengths = [note_length * slower_by] * len(notes)
        else:
            lengths = live_lengths
        files = get_files(CACHE_FOLDER, file_name(name) + f"_seed{seed}", notes, ref_lengths, lengths, seed=seed, **settings)
        live_times, truth, positions = track(*files)
        all_errors.append(np.abs(positions - truth))
    return np.concatenate(all_errors)


def run_case(name, **settings):
    errors = get_errors(name, **settings)
    print(name)
    print_error("OTW vs truth", errors)
    return errors.mean()


def save_piece(name, notes, ref_lengths, live_lengths, lead_silence=0.0):
    files = get_files(AUDIO_FOLDER, name, notes, ref_lengths, live_lengths, lead_silence=lead_silence)
    live_times, truth, positions = track(*files)
    print(name)
    print_error("OTW vs truth", np.abs(positions - truth))
    return live_times, truth, positions


note_lengths = [0.25, 0.5, 1.0, 2.0]
ratios = [1.0, 1.15, 1.3, 1.6]
results_a = []
for length in note_lengths:
    row = []
    for ratio in ratios:
        row.append(run_case(f"A: {length} s notes, live {ratio}x slower", note_length=length, slower_by=ratio))
    results_a.append(row)

patterns = {
    "12 different notes": DISTINCT,
    "2 notes alternating": [64, 67] * 6,
    "pairs": [64, 64, 65, 65, 67, 67, 69, 69, 71, 71, 72, 72],
    "same note x12": [64] * 12,
}
results_b = {}
for name, notes in patterns.items():
    faster = run_case(f"B: {name}, live faster", notes=notes, note_length=0.4, slower_by=0.85)
    slower = run_case(f"B: {name}, live slower", notes=notes, note_length=0.4, slower_by=1.15)
    results_b[name] = [faster, slower]

faster = run_case("B: same note x12 no gap, live faster", notes=[64], note_length=4.8, slower_by=0.85)
slower = run_case("B: same note x12 no gap, live slower", notes=[64], note_length=4.8, slower_by=1.15)
results_b["same note x12, no gap"] = [faster, slower]

lead_times_list = [0, 0.5, 1, 2, 3]
results_c = []
for lead in lead_times_list:
    results_c.append(run_case(f"C: {lead} s of silence at the start", lead_silence=lead))

# imperfections = {
#     "perfect": dict(detune=0, noise=0.0),
#     "default": dict(),
#     "30 cents off": dict(detune=30),
#     "60 cents off": dict(detune=60),
#     "heavy noise": dict(noise=0.02),
#     "vibrato": dict(vibrato=True),
# }
# results_d = {}
# for name, settings in imperfections.items():
#     results_d[name] = run_case(f"D: {name}", **settings)

# count = len(DISTINCT)
# k = np.arange(count)
# tempo_shapes = {
#     "steady slower": np.full(count, 1.15),
#     "gradual slowdown": np.linspace(1.0, 1.6, count),
#     "wobble": 1.15 + 0.3 * np.sin(k / 2.0),
#     "sudden jump": np.where(k < count // 2, 1.0, 1.7),
# }
# results_e = {}
# for name, shape in tempo_shapes.items():
#     results_e[name] = run_case(f"E: {name}", live_lengths=list(0.5 * shape))

gaps = [0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]
gap_faster = []
gap_slower = []
for gap in gaps:
    gap_faster.append(run_gap_case(gap, 0.85, "live faster"))
    gap_slower.append(run_gap_case(gap, 1.15, "live slower"))

repeated = save_piece("edge_repeated_note", [64] * 12, [0.4] * 12, [0.4 * 0.85] * 12)
save_piece("edge_long_notes", DISTINCT, [2.0] * 12, [2.0 * 1.3] * 12)
save_piece("edge_lead_silence", DISTINCT, [0.5] * 12, [0.5 * 1.15] * 12, lead_silence=2.0)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for column, ratio in enumerate(ratios):
    axes[0, 0].plot(note_lengths, [1000 * row[column] for row in results_a], marker="o", label=f"live {ratio}x slower")
axes[0, 0].set_xlabel("note length (s)")
axes[0, 0].set_ylabel("mean error (ms)")
axes[0, 0].set_title("Long held notes")
axes[0, 0].legend()

names = list(results_b.keys())
positions_x = np.arange(len(names))
axes[0, 1].bar(positions_x - 0.2, [1000 * results_b[n][0] for n in names], 0.4, label="live faster")
axes[0, 1].bar(positions_x + 0.2, [1000 * results_b[n][1] for n in names], 0.4, label="live slower")
axes[0, 1].set_xticks(positions_x)
axes[0, 1].set_xticklabels(names, rotation=20, ha="right")
axes[0, 1].set_ylabel("mean error (ms)")
axes[0, 1].set_title("Repeated notes")
axes[0, 1].legend()

axes[1, 0].bar([str(x) for x in lead_times_list], [1000 * x for x in results_c], color="tab:purple")
axes[1, 0].set_xlabel("silence at start of live recording (s)")
axes[1, 0].set_ylabel("mean error (ms)")
axes[1, 0].set_title("Leading silence")

# axes[1, 0].bar(list(results_d.keys()), [1000 * x for x in results_d.values()], color="tab:green")
# axes[1, 0].tick_params(axis="x", rotation=25)
# axes[1, 0].set_ylabel("mean error (ms)")
# axes[1, 0].set_title("D. Out of tune / noise / vibrato")

# axes[1, 1].bar(list(results_e.keys()), [1000 * x for x in results_e.values()], color="tab:orange")
# axes[1, 1].tick_params(axis="x", rotation=25)
# axes[1, 1].set_ylabel("mean error (ms)")
# axes[1, 1].set_title("E. Tempo shape")

live_times, truth, positions = repeated
axes[1, 1].plot(live_times, truth, "k", lw=2, label="truth")
axes[1, 1].plot(live_times, positions, "r", label="OTW")
axes[1, 1].set_xlabel("live time (s)")
axes[1, 1].set_ylabel("reference position (s)")
axes[1, 1].set_title("Same note repeated 12x")
axes[1, 1].legend()

fig.tight_layout()

gap_labels = [str(int(gap * 1000)) for gap in gaps]
plt.figure(figsize=(8, 5))
plt.plot(gap_labels, [1000 * x for x in gap_faster], marker="o", label="live faster")
plt.plot(gap_labels, [1000 * x for x in gap_slower], marker="o", label="live slower")
plt.xlabel("gap between repeated notes (ms)")
plt.ylabel("mean error (ms)")
plt.title("Same note x12: gap size vs error")
plt.legend()
plt.tight_layout()

plt.show()
