"""CLI demo: follow a recording or microphone, with basic matplotlib plots."""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from extract_pitch import extract_pitch
from score_following import ScoreFollower, ScoreReference


def plot_score_following(reference, frames, sample_rate, live=False, save=None):
    """Follow extracted pitches (or microphone chunks when live), and plot OTW."""
    follower = ScoreFollower(reference, sample_rate)
    pitches = reference.pitches(sample_rate)
    times = np.arange(len(pitches)) * follower.hop_size / sample_rate
    fig, (score_ax, path_ax) = plt.subplots(2, 1, figsize=(11, 7))
    score_ax.plot(times, np.where(pitches > 0, pitches, np.nan), lw=1)
    cursor = score_ax.axvline(0, color="red", label="OTW position")
    score_ax.set(title="Score pitches", xlabel="Score time (s)", ylabel="Pitch (Hz)",
                 xlim=(0, reference.duration))
    score_ax.legend()
    path, = path_ax.plot([], [], color="red", label="OTW")
    path_ax.set(xlabel="Live time (s)", ylabel="Score position (s)", ylim=(0, reference.duration))
    path_ax.legend()
    fig.tight_layout()
    positions = []

    def draw():
        if not positions:
            return
        latest = positions[-1]
        cursor.set_xdata([latest["score_seconds"]] * 2)
        path.set_data([p["live_seconds"] for p in positions], [p["score_seconds"] for p in positions])
        path_ax.set_xlim(0, max(1, latest["live_seconds"]))
        score_ax.set_title(f'Measure {latest["measure"]}, offset {latest["measure_offset_quarters"]:.2f} quarters'
                           f' | score {latest["score_seconds"]:.2f} / {reference.duration:.2f} s')

    if live:
        plt.show(block=False)
        print("Listening; close the plot or press Ctrl+C to stop.")
    try:
        for frame in frames:
            if live:
                positions.extend(follower.process_audio(frame))
            else:
                positions.append(follower.update_pitch(frame))
            if live:
                if not plt.fignum_exists(fig.number):
                    break
                draw()
                plt.pause(0.001)
    except KeyboardInterrupt:
        pass
    draw()
    if positions:
        last = positions[-1]
        print(f'Live: {last["live_seconds"]:.2f} s | score: {last["score_seconds"]:.2f} / '
              f'{reference.duration:.2f} s | measure: {last["measure"]} | finished: {last["finished"]}')
    else:
        print("No complete audio frames received.")
    if save:
        fig.savefig(save)
        plt.close(fig)
        print(f"Saved {save}")
    elif not live and plt.fignum_exists(fig.number):
        plt.show()
    return positions


def microphone_chunks(stream, block_size):
    while True:
        samples, overflow = stream.read(block_size)
        if overflow:
            raise RuntimeError("Microphone overflow: audio was dropped; restart the session")
        yield samples[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", help="MusicXML score filename")
    parser.add_argument("audio", nargs="?", help="Live-performance recording to align with the score")
    parser.add_argument("--mic", action="store_true", help="Follow the default microphone instead of a recording")
    parser.add_argument("--part", type=int, default=0, help="Zero-based monophonic part index (default: 0)")
    parser.add_argument("--sample-rate", type=int, default=44100, help="Microphone sample rate (default: 44100)")
    parser.add_argument("--save", help="Save the plot instead of opening a final plot window")
    args = parser.parse_args()
    if bool(args.audio) == args.mic:
        parser.error("provide either an audio filename or --mic")
    if args.sample_rate <= 0:
        parser.error("--sample-rate must be positive")
    try:
        reference = ScoreReference(args.score, part=args.part)
        print(f"Following {reference.parts[reference.part]} ({reference.duration:.2f} score seconds)")
        block_size = 4096
        if args.mic:
            import sounddevice as sd
            with sd.InputStream(samplerate=args.sample_rate, channels=1, dtype="float32") as stream:
                plot_score_following(reference, microphone_chunks(stream, block_size), args.sample_rate,
                                     live=True, save=args.save)
        else:
            pitches = extract_pitch(args.audio)
            plot_score_following(reference, pitches, sf.info(args.audio).samplerate, save=args.save)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
