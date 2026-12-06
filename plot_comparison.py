from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np

from dtw import dtw
from extract_pitch import extract_pitch
from run_librosa import librosa_pitch
from run_otw import run_otw


def plot_otw_dtw(file1, file2):
    pitches, frames, costs, path = run_otw(file1, file2)
    Cmat = np.vstack(costs)
    otw_path = np.array(path)
    print("OTW done")
    print(len(path))

    # libC, libD, path= librosa_pitch(file1, file2)
    print("DTW done")

    seqA = np.asarray(extract_pitch(file1))
    seqB = np.asarray(extract_pitch(file2))

    # C, D, pathaubdio=dtw(seqA, seqB)
    # pathaubdio=np.array(pathaubdio)
    # live is col and ref is row such that every live frame an be compared with every reference frame
    seqA = np.array(seqA)[:, None]
    seqB = np.array(seqB)[None, :]
    C = np.abs(np.log2(seqA + 1e-6) - np.log2(seqB + 1e-6))
    C = np.where(np.isnan(seqA) | np.isnan(seqB), 0.2, C)
    D, pathaubio = librosa.sequence.dtw(C=C)
    pathaubio = pathaubio[::-1]

    seqB = seqB.T
    print("Reference length:", len(seqA))
    print("Live length:", len(seqB))

    print("DTW path start:", pathaubio[0])
    print("DTW path end:", pathaubio[-1])

    print("Expected endpoint:", (len(seqA) - 1, len(seqB) - 1))

    plt.imshow(D, origin="lower", aspect="auto", cmap="viridis")
    plt.plot(otw_path[:, 1], otw_path[:, 0], color="red", label="OTW")
    # plt.plot(path[:,1], path[:,0], color="cyan", label="Librosa")
    plt.plot(pathaubio[:, 1], pathaubio[:, 0], color="cyan", label="DTW")
    plt.title("OTW vs DTW Cost Matrix")
    plt.legend()
    plt.xlabel("Reference Index j")
    plt.ylabel("Time Index t")
    plt.show()


OBOE_DIR = Path(__file__).resolve().parent / "oboe_audios"

if __name__ == "__main__":
    plot_otw_dtw(OBOE_DIR / "Etude1_normal.wav", OBOE_DIR / "Etude1_mixed.wav")
    # plot_otw_dtw(OBOE_DIR / "Etude2_normal.wav", OBOE_DIR / "Etude2_fast.wav")
