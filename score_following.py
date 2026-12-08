"""MusicXML references and incremental, monophonic audio-to-score alignment."""
from bisect import bisect_right
from pathlib import Path
from xml.etree import ElementTree as ET

import aubio
import numpy as np
from music21 import converter

from extract_pitch import HOP_SIZE_GLOBAL
from otw import OTW


class ScoreReference:
    def __init__(self, xml, part=0):
        """Load MusicXML using its encoded tempo, defaulting to quarter = 120.

        Repeats are expanded, pitches are sounding Hz, and rests are zero.
        Grace notes have no timed frames. Select a monophonic part by index.
        """
        if isinstance(xml, Path) or (isinstance(xml, str) and not xml.lstrip().startswith("<")):
            xml = Path(xml).read_bytes()
        if isinstance(xml, bytes):
            xml = xml.decode("utf-8-sig")
        try:
            root = ET.fromstring(xml)
            for element in root.iter():
                element.tag = element.tag.rsplit("}", 1)[-1]
            if root.tag != "score-partwise":
                raise ValueError("Expected score-partwise MusicXML")
            # Older music21 releases ignore playback-only <sound tempo="...">.
            # Give these a metronome mark so they participate in the tempo map.
            for parent in list(root.iter()):
                for sound in list(parent.findall("sound")):
                    if "tempo" not in sound.attrib or (parent.tag == "direction" and parent.find(".//metronome") is not None):
                        continue
                    direction = parent
                    if parent.tag == "measure":
                        direction = ET.Element("direction")
                        parent.insert(list(parent).index(sound), direction)
                    metronome = ET.SubElement(ET.SubElement(direction, "direction-type"), "metronome")
                    ET.SubElement(metronome, "beat-unit").text = "quarter"
                    ET.SubElement(metronome, "per-minute").text = sound.attrib["tempo"]
            score = converter.parseData(ET.tostring(root, encoding="unicode"), format="musicxml")
            score = score.expandRepeats().toSoundingPitch()
        except Exception as exc:
            raise ValueError("Could not parse or expand MusicXML") from exc
        self.parts = [p.partName or str(p.id) for p in score.parts]
        if not 0 <= part < len(self.parts):
            raise ValueError("part must be a valid zero-based part index")
        self.part = part
        selected = score.parts[part]
        # Use the whole score's tempo map: tempo is often printed in part 1 only.
        # music21 fills regions without tempo marks with quarter = 120.
        boundaries = score.flatten().metronomeMarkBoundaries()
        self.quarters, self.seconds, self.rates = [], [], []
        elapsed = 0.0
        for start, end, mark in boundaries:
            quarter_bpm = mark.getQuarterBPM()
            if quarter_bpm is None or not np.isfinite(quarter_bpm) or quarter_bpm <= 0:
                raise ValueError("Score tempos must be finite and positive")
            rate = 60.0 / quarter_bpm
            self.quarters.append(float(start))
            self.seconds.append(elapsed)
            self.rates.append(rate)
            elapsed += float(end - start) * rate

        self.notes = []
        previous_end = 0.0
        for n in selected.flatten().notesAndRests:
            start, length = float(n.offset), float(n.quarterLength)
            if length == 0:  # untimed ornament/grace note
                continue
            if n.isChord or start < previous_end - 1e-8:
                raise ValueError("Select a monophonic part; chords/overlapping voices are unsupported")
            end = start + length
            self.notes.append(dict(
                start_seconds=self.to_seconds(start), end_seconds=self.to_seconds(end),
                quarter_offset=start, duration_quarters=length,
                measure=n.measureNumber, pitch_hz=0.0 if n.isRest else float(n.pitch.frequency),
            ))
            previous_end = end
        if not self.notes or not any(n["pitch_hz"] > 0 for n in self.notes):
            raise ValueError("Selected part must contain timed pitched notes")
        self.duration = self.to_seconds(float(selected.highestTime))
        self.measures = [(float(m.offset), m.number) for m in selected.getElementsByClass("Measure")]
        self.measure_starts = [m[0] for m in self.measures]

    def to_seconds(self, quarter):
        i = max(0, bisect_right(self.quarters, quarter) - 1)
        return self.seconds[i] + (quarter - self.quarters[i]) * self.rates[i]

    def pitches(self, sample_rate=44100, hop_size=HOP_SIZE_GLOBAL):
        """One exact reference pitch for each frame start (no audio synthesis)."""
        if sample_rate <= 0 or hop_size <= 0:
            raise ValueError("sample_rate and hop_size must be positive")
        times = np.arange(int(np.ceil(self.duration * sample_rate / hop_size))) * hop_size / sample_rate
        pitches = np.zeros(len(times), dtype=np.float32)
        for n in self.notes:
            a, b = np.searchsorted(times, [n["start_seconds"], n["end_seconds"]])
            pitches[a:b] = n["pitch_hz"]
        return pitches

    def position(self, seconds):
        seconds = min(max(0.0, seconds), self.duration)
        i = max(0, bisect_right(self.seconds, seconds) - 1)
        quarter = self.quarters[i] + (seconds - self.seconds[i]) / self.rates[i]
        m = max(0, bisect_right(self.measure_starts, quarter) - 1)
        return dict(score_seconds=seconds, quarter_offset=quarter,
                    measure=self.measures[m][1] if self.measures else None,
                    measure_offset_quarters=quarter - self.measure_starts[m] if self.measures else quarter)


class ScoreFollower:
    def __init__(self, reference, sample_rate=44100, part=0):
        """Follow a MusicXML filename or ScoreReference at the input audio rate.

        process_audio accepts mono sample chunks; update_pitch accepts one Hz
        value per hop. Create a new follower to restart from the beginning.
        """
        self.reference = reference if isinstance(reference, ScoreReference) else ScoreReference(reference, part)
        self.sample_rate = sample_rate
        self.hop_size = HOP_SIZE_GLOBAL
        pitches = self.reference.pitches(sample_rate, self.hop_size)
        # Prefer diagonal moves on sustained notes, where pitch alone gives ties.
        self.otw = OTW(pitches, wait_for_note=bool(pitches[0] > 0), diagonal_penalty=0.01)
        self.detector = aubio.pitch("yinfast", 2048, self.hop_size, sample_rate)
        self.detector.set_unit("Hz")
        self.detector.set_tolerance(0.15)
        self.detector.set_silence(-60)
        self.pending = np.empty(0, dtype=np.float32)
        self.frames = 0

    def update_pitch(self, pitch):
        """Accept one live pitch frame in Hz; zero/nonfinite values mean silence."""
        pitch = float(pitch)
        j = self.otw.update(pitch if np.isfinite(pitch) and pitch > 0 else 0.0)
        self.frames += 1
        position = self.reference.position(j * self.hop_size / self.sample_rate)
        return dict(position, reference_frame=j, live_seconds=self.frames * self.hop_size / self.sample_rate,
                    finished=j == self.otw.lenR - 1)

    def process_audio(self, samples):
        """Buffer arbitrary chunks of mono float32 PCM; return one update per hop."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1 or not np.all(np.isfinite(samples)):
            raise ValueError("Audio must contain finite mono samples")
        self.pending = np.concatenate((self.pending, samples))
        updates = []
        consumed = len(self.pending) // self.hop_size * self.hop_size
        for start in range(0, consumed, self.hop_size):
            pitch = float(self.detector(self.pending[start:start + self.hop_size])[0])
            if self.detector.get_confidence() < 0.5:
                pitch = 0.0
            updates.append(self.update_pitch(pitch))
        self.pending = self.pending[consumed:].copy()
        return updates
