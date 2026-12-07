"""
evaluate_etude.py - cross-check live pitch against truth.csv and a reference recording.

expected files:
    audio/NAME_live.wav    the live performance
    audio/NAME_ref.wav     the reference performance
    audio/NAME_truth.csv   the correct notes: start, end, pitch  (see load_truth)

./results file
just run python evaluate_etude.py audio NAME (assuming it has a live, ref, and truth file)
Results (figures + frames csv) go to ./results by default (--out to change).

algo
  1. extracts pitch from live.wav and ref.wav using yinfast
  2. aligns live to ref with OTW, so every live frame gets a reference pitch.
  3. Looks up the correct note for every live frame from truth.csv.

Typical use of pitch_eval (frame by frame, same hop as extract_pitch.py):

    ev = PitchEvaluator(tolerance_cents=30, confirm_frames=15)
    for live_hz, ref_hz in zip(live_pitches, reference_pitches):
        result = ev.update(live_hz, ref_hz)
        print(result.status, result.cents)
"""
import argparse
import bisect
import csv
import math
import os
import re
from collections import Counter

import aubio
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

from extract_pitch import extract_pitch
from pitch_eval import (CORRECT, FLAT, NO_PITCH, REST, SHARP, PitchEvaluator,
                        cents_between, is_voiced, ms_to_frames)

try:
    from otw import OTW
except ImportError:
    from otw_arzt import OTW

HOP = 256       # must match extract_pitch.py
BUFFER = 2048   # must match extract_pitch.py

COLORS = {CORRECT: "#009E73", SHARP: "#D55E00", FLAT: "#0072B2",
          NO_PITCH: "#cccccc", REST: "#eeeeee"}

# ------------------------------------------------------------------ note maths
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BASE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")


def hz_to_midi(hz):
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_hz(m):
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def midi_to_name(m):
    n = int(round(m))
    return "%s%d" % (NAMES[n % 12], n // 12 - 1)


def parse_pitch(text):
    """Note name ('C4', 'F#3', 'Bb2'), MIDI number, or Hz -> MIDI float. None = rest."""
    s = str(text).strip()
    if s == "" or s.lower() in ("rest", "r", "nan", "none"):
        return None
    m = NOTE_RE.match(s)
    if m:
        letter, acc, octave = m.groups()
        semis = BASE[letter.upper()] + (1 if acc == "#" else -1 if acc == "b" else 0)
        return 12.0 * (int(octave) + 1) + semis
    x = float(s)
    if x <= 0:
        return None
    return x if x <= 127 else hz_to_midi(x)   # <=127 -> MIDI, otherwise Hz


# ------------------------------------------------------------------ truth.csv
START_NAMES = ("start", "onset", "start_time", "begin", "time", "t0", "onset_time", "start_s")
END_NAMES = ("end", "offset", "end_time", "stop", "t1", "offset_time", "end_s")
DUR_NAMES = ("duration", "dur", "length")
PITCH_NAMES = ("pitch", "midi", "note", "hz", "freq", "frequency", "midi_pitch",
               "note_name", "pitch_hz")
LIVE_NAMES = ("live_sec", "live_time", "live_s", "live", "t_live")   # alignment-style truth
REF_NAMES = ("ref_sec", "ref_time", "ref_s", "ref", "t_ref")


def _find_col(fields, names):
    lowered = {f.strip().lower(): f for f in fields}
    for n in names:
        if n in lowered:
            return lowered[n]
    return None


def _to_float(text):
    try:
        return float(str(text).strip())
    except ValueError:
        return None


def load_truth(path):
    """Read truth.csv. Two layouts are understood (times in seconds):

    1. alignment: columns live_sec, ref_sec  -> {"kind": "alignment", "live": [...], "ref": [...]}
       (which reference time each live time corresponds to)
    2. notes: start, end (or duration), pitch -> {"kind": "notes", "notes": [(start, end, midi), ...]}
       (the end can be an end column, a duration column, or the next note's start)
    Edit the *_NAMES lists above if your headers differ.
    """
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)

    c_live = _find_col(fields, LIVE_NAMES)
    c_ref = _find_col(fields, REF_NAMES)
    if c_live is not None and c_ref is not None:
        pairs = []
        for r in rows:
            a, b = _to_float(r[c_live]), _to_float(r[c_ref])
            if a is not None and b is not None:
                pairs.append((a, b))
        if len(pairs) < 2:
            raise SystemExit("Need at least two rows of live/ref times in %s" % path)
        pairs.sort()
        return {"kind": "alignment",
                "live": np.array([p[0] for p in pairs]),
                "ref": np.array([p[1] for p in pairs])}

    c_start = _find_col(fields, START_NAMES)
    c_end = _find_col(fields, END_NAMES)
    c_dur = _find_col(fields, DUR_NAMES)
    c_pitch = _find_col(fields, PITCH_NAMES)
    if c_start is None or c_pitch is None:
        raise SystemExit(
            "Could not recognise the columns in %s.\nFound: %s\n"
            "Expected either live_sec + ref_sec (alignment), or start + pitch (notes). "
            "Add your header names to the *_NAMES lists in evaluate_etude.py." % (path, fields))

    raw = []  # (start, end_or_None, midi_or_None)
    for r in rows:
        start = _to_float(r[c_start])
        if start is None:
            continue
        end = _to_float(r[c_end]) if c_end else None
        if end is None and c_dur:
            dur = _to_float(r[c_dur])
            end = start + dur if dur is not None else None
        raw.append((start, end, parse_pitch(r[c_pitch])))
    raw.sort(key=lambda x: x[0])

    known = [e - s for s, e, _ in raw if e is not None]
    fallback = float(np.median(known)) if known else 0.5
    notes = []
    for i, (s, e, midi) in enumerate(raw):
        if e is None:
            e = raw[i + 1][0] if i + 1 < len(raw) else s + fallback
        if midi is not None:
            notes.append((s, e, midi))
    if not notes:
        raise SystemExit("No notes found in %s" % path)
    return {"kind": "notes", "notes": notes}


# ------------------------------------------------------------------ pitch + alignment
def get_samplerate(path):
    src = aubio.source(path, 0, HOP)
    sr = src.samplerate
    src.close()
    return sr


def load_pitch(path, fmin, fmax):
    """aubio pitch per frame; anything unvoiced or outside [fmin, fmax] becomes 0.0."""
    raw = extract_pitch(path)
    f0 = np.array([float(x) if is_voiced(x) and fmin <= x <= fmax else 0.0 for x in raw])
    return f0, get_samplerate(path)


def frame_times(n, sr):
    """Centre time of each aubio frame (frame k analyses the BUFFER samples ending at (k+1)*HOP)."""
    return np.maximum(0.0, ((np.arange(n) + 1) * HOP - BUFFER / 2.0) / sr)


def align(live_f0, ref_f0, c):
    otw = OTW(np.asarray(ref_f0), max_run_count=3, c=c)
    return np.array([int(otw.update(u)) for u in live_f0])


def note_index_at(starts, ends, t):
    i = bisect.bisect_right(starts, t) - 1
    return i if i >= 0 and t < ends[i] else -1


def smooth_voiced(f0, w=5):
    """Median-filter the voiced frames of a pitch track (removes one-frame glitches)."""
    out = f0.copy()
    h = w // 2
    for i in range(len(f0)):
        if f0[i] > 0:
            win = [x for x in f0[max(0, i - h):i + h + 1] if x > 0]
            out[i] = float(np.median(win))
    return out


def segment_notes(f0, min_frames=8, split_cents=60.0):
    """Split a pitch track into notes, for truth files that have no note list.

    A note is a run of voiced frames whose pitch stays within split_cents of the
    note's running median; silence or a bigger jump ends it. Runs shorter than
    min_frames are dropped. Returns [(first_frame, last_frame, median_hz), ...].
    """
    f = smooth_voiced(np.asarray(f0, dtype=float))
    segs, buf, start = [], [], 0

    def close(end):
        if len(buf) >= min_frames:
            segs.append((start, end, float(np.median(buf))))

    for i, x in enumerate(f):
        if x > 0 and buf and abs(cents_between(x, float(np.median(buf)))) > split_cents:
            close(i - 1)
            buf = []
        if x > 0:
            if not buf:
                start = i
            buf.append(x)
        else:
            if buf:
                close(i - 1)
            buf = []
    if buf:
        close(len(f) - 1)
    return segs


# ------------------------------------------------------------------ evaluation
def run_eval(live_f0, target_hz, **kwargs):
    ev = PitchEvaluator(**kwargs)
    return [ev.update(l, r) for l, r in zip(live_f0, target_hz)]


def cents_array(results):
    return np.array([np.nan if r.cents is None else r.cents for r in results])


def note_stats(notes, note_idx, live_f0, truth_res, ref_res, tol, trim=0.2):
    """Per-note numbers. The first/last `trim` of each note's frames are skipped
    (onset transients and alignment edges)."""
    rows = []
    for n, (start, end, midi) in enumerate(notes):
        target = midi_to_hz(midi)
        ks = np.where(note_idx == n)[0]
        row = dict(n=n, midi=midi, target=target, frames=len(ks), voiced=0.0,
                   median=np.nan, q1=np.nan, q3=np.nan, verdict="missed",
                   truth_status="-", ref_status="-")
        if len(ks):
            lo = int(len(ks) * trim)
            core = ks[lo:len(ks) - lo] if len(ks) - 2 * lo > 0 else ks
            cents = [cents_between(live_f0[k], target) for k in core if live_f0[k] > 0]
            row["voiced"] = len(cents) / len(core)
            if cents:
                row["median"] = float(np.median(cents))
                row["q1"], row["q3"] = (float(v) for v in np.percentile(cents, [25, 75]))
                row["verdict"] = (SHARP if row["median"] > tol else
                                  FLAT if row["median"] < -tol else CORRECT)
            else:
                row["verdict"] = "no pitch"
            for key, res in (("truth_status", truth_res), ("ref_status", ref_res)):
                c = Counter(res[k].status for k in ks if res[k].status in (CORRECT, SHARP, FLAT))
                if c:
                    row[key] = c.most_common(1)[0][0]
        rows.append(row)
    return rows


def print_table(rows):
    print("\n%3s %-5s %8s %6s %7s %9s  %-9s %-9s %-9s" % (
        "#", "note", "target", "frames", "voiced", "median", "truth", "evaluator", "evaluator"))
    print("%3s %-5s %8s %6s %7s %9s  %-9s %-9s %-9s" % (
        "", "", "(Hz)", "", "", "(cents)", "verdict", "vs truth", "vs ref"))
    for r in rows:
        med = "%+.1f" % r["median"] if np.isfinite(r["median"]) else "-"
        print("%3d %-5s %8.1f %6d %6.0f%% %9s  %-9s %-9s %-9s" % (
            r["n"], midi_to_name(r["midi"]), r["target"], r["frames"], 100 * r["voiced"],
            med, r["verdict"], r["truth_status"], r["ref_status"]))


# ------------------------------------------------------------------ plots
def _midi_array(hz):
    return np.array([hz_to_midi(x) if x > 0 else np.nan for x in hz])


def _draw_strip(ax, y, statuses, t, dt):
    i = 0
    while i < len(statuses):
        j = i
        while j < len(statuses) and statuses[j] == statuses[i]:
            j += 1
        ax.broken_barh([(t[i] - dt / 2, t[j - 1] - t[i] + dt)], (y - 0.35, 0.7),
                       facecolors=COLORS[statuses[i]], linewidth=0)
        i = j


def plot_overview(path, title, t, live_f0, expected_hz, ref_hz, truth_res, ref_res, tol,
                  align_err=None, truth_label="truth note"):
    live_m, exp_m, ref_m = _midi_array(live_f0), _midi_array(expected_hz), _midi_array(ref_hz)
    dt = (t[-1] - t[0]) / max(1, len(t) - 1)
    extra = align_err is not None
    fig, axes = plt.subplots(4 if extra else 3, 1, figsize=(13, 11 if extra else 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 1] + ([1.3] if extra else [])})
    a1, a2, a3 = axes[0], axes[1], axes[2]

    # 1: pitch (as note numbers) with the correct notes underneath
    a1.plot(t, exp_m, color="0.65", lw=6, alpha=0.7, solid_capstyle="butt")
    a1.plot(t, ref_m, color="k", lw=0.9, ls="--")
    a1.scatter(t, live_m, s=5, c=[COLORS[r.status] for r in truth_res], zorder=3)
    vals = exp_m[np.isfinite(exp_m)]
    if len(vals):
        a1.set_ylim(vals.min() - 3, vals.max() + 3)
    a1.yaxis.set_major_locator(MultipleLocator(1 if np.ptp(vals) <= 28 else 2))
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: midi_to_name(v)))
    a1.set_ylabel("pitch")
    a1.legend(handles=[
        Patch(color="0.65", label=truth_label),
        Line2D([], [], color="k", ls="--", lw=0.9, label="reference (OTW-aligned)"),
        Line2D([], [], marker="o", ls="", color=COLORS[CORRECT], label="live: correct"),
        Line2D([], [], marker="o", ls="", color=COLORS[SHARP], label="live: sharp"),
        Line2D([], [], marker="o", ls="", color=COLORS[FLAT], label="live: flat")],
        loc="upper right", ncol=5, fontsize=8, frameon=False)
    a1.set_title(title)

    # 2: error in cents against the correct note
    ct = cents_array(truth_res)
    a2.axhspan(-tol, tol, color=COLORS[CORRECT], alpha=0.12, lw=0)
    a2.axhline(0, color="k", lw=0.6)
    a2.scatter(t, ct, s=5, c=[COLORS[r.status] for r in truth_res])
    a2.set_ylim(-120, 120)
    a2.set_ylabel("cents vs truth\n(+ sharp / - flat)")

    # 3: what the evaluator says, two ways
    _draw_strip(a3, 1, [r.status for r in truth_res], t, dt)
    _draw_strip(a3, 0, [r.status for r in ref_res], t, dt)
    a3.set_yticks([0, 1])
    a3.set_yticklabels(["vs reference\n(OTW)", "vs truth"])
    a3.set_ylim(-0.6, 1.6)
    if extra:   # how far OTW's position is from the true position, in ms
        a4 = axes[3]
        a4.axhline(0, color="k", lw=0.6)
        a4.plot(t, 1000.0 * np.asarray(align_err), color="0.25", lw=1)
        a4.set_ylabel("OTW time error (ms)\n(+ ahead of truth)")
        a4.set_xlabel("live time (s)")
    else:
        a3.set_xlabel("live time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_notes(path, title, rows, tol):
    n = len(rows)
    x = np.arange(n)
    med = np.array([r["median"] for r in rows])
    q1 = np.array([r["q1"] for r in rows])
    q3 = np.array([r["q3"] for r in rows])
    cols = [COLORS.get(r["verdict"], "#999999") for r in rows]
    fig, ax = plt.subplots(figsize=(max(8, n * 0.35), 5))
    ax.bar(x, np.nan_to_num(med), color=cols)
    ok = np.isfinite(med)
    ax.errorbar(x[ok], med[ok], yerr=[med[ok] - q1[ok], q3[ok] - med[ok]],
                fmt="none", ecolor="k", lw=1, capsize=2)
    for xi, r in zip(x, rows):
        if not np.isfinite(r["median"]):
            ax.plot(xi, 0, "x", color="0.4")       # note with no usable pitch
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(tol, color="0.4", ls="--", lw=0.8)
    ax.axhline(-tol, color="0.4", ls="--", lw=0.8)
    lim = max(60.0, min(150.0, 1.2 * np.nanmax(np.abs(med)) if ok.any() else 60.0))
    ax.set_ylim(-lim, lim)
    step = max(1, n // 30)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([midi_to_name(r["midi"]) for r in rows][::step], rotation=90, fontsize=8)
    ax.set_xlabel("note (in order of the piece)")
    ax.set_ylabel("median error vs target note (cents)\nbars: 25-75th percentile")
    ax.legend(handles=[Patch(color=COLORS[CORRECT], label="correct"),
                       Patch(color=COLORS[SHARP], label="sharp"),
                       Patch(color=COLORS[FLAT], label="flat")], frameon=False, ncol=3)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the audio, e.g. audio")
    ap.add_argument("name", help="file prefix, e.g. Etude2 for Etude2_live.wav / _ref.wav / _truth.csv")
    ap.add_argument("--out", default="results", help="where to save figures and csv (default: results)")
    ap.add_argument("--truth-time", choices=["live", "ref"], default="live",
                    help="are truth.csv times in live-recording time or reference time? (default live)")
    ap.add_argument("--tolerance", type=float, default=30.0, help="in-tune window, +/- cents")
    ap.add_argument("--confirm-ms", type=float, default=90.0,
                    help="out-of-tune this long before it is flagged")
    ap.add_argument("--recover-ms", type=float, default=25.0,
                    help="in tune this long before returning to correct")
    ap.add_argument("--fmin", type=float, default=60.0)
    ap.add_argument("--fmax", type=float, default=2000.0)
    ap.add_argument("--window", type=int, default=100, help="OTW search width c (frames)")
    ap.add_argument("--save-only", action="store_true", help="save figures without opening windows")
    args = ap.parse_args()

    live_path = os.path.join(args.folder, args.name + "_live.wav")
    ref_path = os.path.join(args.folder, args.name + "_ref.wav")
    truth_path = os.path.join(args.folder, args.name + "_truth.csv")
    for p in (live_path, ref_path, truth_path):
        if not os.path.isfile(p):
            raise SystemExit("File not found: %s (run from the project folder, or check the name)" % p)
    os.makedirs(args.out, exist_ok=True)

    truth = load_truth(truth_path)
    if truth["kind"] == "notes":
        notes = truth["notes"]
        starts, ends = [n[0] for n in notes], [n[1] for n in notes]
        midis = [n[2] for n in notes]
        print("truth: %d notes, %.2f s to %.2f s" % (len(notes), starts[0], ends[-1]))
    else:
        print("truth: live-to-reference time alignment, %d points" % len(truth["live"]))

    live_f0, sr_live = load_pitch(live_path, args.fmin, args.fmax)
    ref_f0, sr_ref = load_pitch(ref_path, args.fmin, args.fmax)
    t_live, t_ref = frame_times(len(live_f0), sr_live), frame_times(len(ref_f0), sr_ref)
    print("live: %d frames (%.1f%% voiced)   ref: %d frames (%.1f%% voiced)" % (
        len(live_f0), 100 * np.mean(live_f0 > 0), len(ref_f0), 100 * np.mean(ref_f0 > 0)))

    js = align(live_f0, ref_f0, args.window)
    ref_hz = ref_f0[js]
    print("OTW finished at reference frame %d of %d (%.0f%%)" % (
        js[-1], len(ref_f0) - 1, 100.0 * js[-1] / max(1, len(ref_f0) - 1)))

    align_err, truth_label = None, "truth note"
    if truth["kind"] == "notes":
        lookup_t = t_live if args.truth_time == "live" else t_ref[js]
        note_idx = np.array([note_index_at(starts, ends, t) for t in lookup_t])
        expected_hz = np.array([midi_to_hz(midis[i]) if i >= 0 else 0.0 for i in note_idx])
    else:
        # the true reference time of every live frame, then the reference pitch there
        true_ref_t = np.interp(t_live, truth["live"], truth["ref"])
        true_idx = np.clip(np.rint(np.interp(true_ref_t, t_ref, np.arange(len(t_ref)))).astype(int),
                           0, len(ref_f0) - 1)
        expected_hz = ref_f0[true_idx]
        segs = segment_notes(ref_f0)
        notes = [(t_ref[s], t_ref[e], hz_to_midi(hz)) for s, e, hz in segs]
        ref_note = np.full(len(ref_f0), -1)
        for n, (s, e, _) in enumerate(segs):
            ref_note[s:e + 1] = n
        note_idx = ref_note[true_idx]
        print("reference split into %d notes" % len(segs))
        align_err = t_ref[js] - true_ref_t          # seconds, + = OTW ahead of truth
        a = np.abs(align_err)
        print("OTW time error vs truth: median %.0f ms, 90th pct %.0f ms, max %.0f ms; "
              "%.0f%% of frames within 250 ms" % (1000 * np.median(a), 1000 * np.percentile(a, 90),
                                                   1000 * a.max(), 100 * np.mean(a <= 0.25)))
        truth_label = "reference at true position"

    kw = dict(tolerance_cents=args.tolerance,
              confirm_frames=ms_to_frames(args.confirm_ms, HOP, sr_live),
              recover_frames=ms_to_frames(args.recover_ms, HOP, sr_live))
    truth_res = run_eval(live_f0, expected_hz, **kw)
    ref_res = run_eval(live_f0, ref_hz, **kw)

    rows = note_stats(notes, note_idx, live_f0, truth_res, ref_res, args.tolerance)
    print_table(rows)

    # overall numbers
    ct = cents_array(truth_res)
    ok = np.isfinite(ct)
    if ok.any():
        print("\nlive vs truth, voiced frames inside notes: median %+.1f cents, "
              "%.1f%% beyond +/-%g cents, %.1f%% beyond +/-100" % (
                  np.median(ct[ok]), 100 * np.mean(np.abs(ct[ok]) > args.tolerance),
                  args.tolerance, 100 * np.mean(np.abs(ct[ok]) > 100)))
        print("  (a large median offset usually means a tuning difference, e.g. A=442, not bad playing)")
    judged = [(a.status, b.status) for a, b in zip(truth_res, ref_res)
              if a.status in (CORRECT, SHARP, FLAT) and b.status in (CORRECT, SHARP, FLAT)]
    if judged:
        agree = np.mean([a == b for a, b in judged])
        print("evaluator vs truth and evaluator vs OTW reference agree on %.1f%% of %d frames" % (
            100 * agree, len(judged)))
    verdicts = Counter(r["verdict"] for r in rows)
    print("notes by verdict:", dict(verdicts))

    # outputs
    out_csv = os.path.join(args.out, args.name + "_frames.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "live_hz", "ref_aligned_hz", "expected_hz", "note_index", "ref_index",
                    "cents_vs_truth", "status_vs_truth", "cents_vs_ref", "status_vs_ref"])
        cr = cents_array(ref_res)
        for k in range(len(live_f0)):
            w.writerow(["%.4f" % t_live[k], "%.2f" % live_f0[k], "%.2f" % ref_hz[k],
                        "%.2f" % expected_hz[k], note_idx[k], js[k],
                        "" if np.isnan(ct[k]) else "%.1f" % ct[k], truth_res[k].status,
                        "" if np.isnan(cr[k]) else "%.1f" % cr[k], ref_res[k].status])
    title = args.name
    plot_overview(os.path.join(args.out, args.name + "_overview.png"), title, t_live, live_f0,
                  expected_hz, ref_hz, truth_res, ref_res, args.tolerance,
                  align_err=align_err, truth_label=truth_label)
    plot_notes(os.path.join(args.out, args.name + "_notes.png"), title + ": per-note error",
               rows, args.tolerance)
    print("\nsaved %s_overview.png, %s_notes.png, %s_frames.csv in %s" % (
        args.name, args.name, args.name, args.out))
    if not args.save_only:
        plt.show()


if __name__ == "__main__":
    main()
