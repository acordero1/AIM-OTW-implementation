import aubio
import numpy as np
from extract_pitch import HOP_SIZE_GLOBAL

def extract_loudness(filename):
    source = aubio.source(filename, samplerate=0, hop_size=HOP_SIZE_GLOBAL)
    loudness = []
    peak = 0.01

    while True:
        samples, read = source()

        if(read<HOP_SIZE_GLOBAL):
            break

        volume = float(np.sqrt(np.mean(samples ** 2)))
        peak = max(volume, peak * 0.99, 0.01)
        loudness.append(volume / peak)

    return loudness
