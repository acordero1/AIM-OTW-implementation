"""
pitch_eval.py - decide whether a live pitch is sharp, flat, or correct relative to a reference pitch, one frame at a time.

when implementing otw, change ref_hz to smthn like reference_pitches[j], where j is
the reference index OTW returns for the current live frame.
"""
import math
from collections import namedtuple

CORRECT = "correct"
SHARP = "sharp"
FLAT = "flat"
NO_PITCH = "no_pitch"  # live side: nothing detected (silence / filtered out)
REST = "rest"          # reference side: no note at this position

#status: result shown after analysis
#cents:  instantaneous error in cents (+ = sharp, - = flat), none if not computable
#raw:    raw data, either CORRECT, SHARP, FLAT, NO_PITCH, or REST
Evaluation = namedtuple("Evaluation", ["status", "cents", "raw"])


def is_voiced(hz):
    #if usable, return true
    return hz is not None and math.isfinite(hz) and hz > 0.0


def cents_between(live_hz, ref_hz):
    #distance in cents. pos = sharp, neg = flat.
    return 1200.0 * math.log2(live_hz / ref_hz)


def wrap_to_octave(cents):
    #wraps a cents value to the range [-600, +600) so octave errors are ignored.
    return (cents + 600.0) % 1200.0 - 600.0


def ms_to_frames(ms, hop_size, samplerate):
    #convert a time in milliseconds to a number of frames, given the hop size and sample rate.
    return max(1, int(round(ms / 1000.0 * samplerate / hop_size)))


class PitchEvaluator:
    def __init__(self, tolerance_cents=30.0, confirm_frames=15,
                 recover_frames=4, new_note_cents=50.0, wrap_octaves=False):
        self.tolerance_cents = float(tolerance_cents) #how far from the reference still counts as in tune
        self.confirm_frames = max(1, int(confirm_frames)) #how many consecutive out of tune frames are needed before changing status to sharp/flat 
        self.recover_frames = max(1, int(recover_frames)) #how many consecutive in tune frames are needed before changing status to correct
        self.new_note_cents = float(new_note_cents) #if reference pitch jumps by more than this between frames, start fresh (new note)
        self.wrap_octaves = wrap_octaves #true = ignore octave errors
        self.reset()

    def reset(self):
        self.state = CORRECT     #current debounced status
        self._pending = None     #candidate status being counted up
        self._count = 0          #consecutive frames supporting the candidate
        self._last_ref = None    #previous reference pitch, to detect note changes

    def _start_new_note(self):
        self.state = CORRECT
        self._pending = None
        self._count = 0

    def _advance(self, raw):
        if raw == self.state:            #agrees with current status: nothing pending
            self._pending = None
            self._count = 0
            return
        if raw == self._pending:
            self._count += 1
        else:
            self._pending = raw
            self._count = 1
        needed = self.recover_frames if raw == CORRECT else self.confirm_frames
        if self._count >= needed:
            self.state = raw
            self._pending = None
            self._count = 0

    def update(self, live_hz, ref_hz):
        #Feed one frame of live pitch and the matching reference pitch (Hz).
        #case of rest/silence
        if not is_voiced(ref_hz):
            self._last_ref = None
            self._start_new_note()
            return Evaluation(REST, None, REST)

        #don't start a new note unless the reference pitch has changed significantly
        if (self._last_ref is None
                or abs(cents_between(ref_hz, self._last_ref)) > self.new_note_cents):
            self._start_new_note()
        self._last_ref = ref_hz

        # report unusuable pitch, don't reset counter.
        if not is_voiced(live_hz):
            return Evaluation(NO_PITCH, None, NO_PITCH)

        cents = cents_between(live_hz, ref_hz)
        if self.wrap_octaves:
            cents = wrap_to_octave(cents)

        if cents > self.tolerance_cents:
            raw = SHARP
        elif cents < -self.tolerance_cents:
            raw = FLAT
        else:
            raw = CORRECT

        self._advance(raw)
        return Evaluation(self.state, cents, raw)


def evaluate_sequence(live, ref, **kwargs):
    """Run a whole pitch track (e.g. for testing / plotting) and return one
    Evaluation per frame. kwargs go to PitchEvaluator."""
    ev = PitchEvaluator(**kwargs)
    return [ev.update(l, r) for l, r in zip(live, ref)]


if __name__ == "__main__":
    #self-test with synthetic data. 
    import random

    random.seed(0)
    A4 = 440.0

    def shifted(hz, cents):
        return hz * 2.0 ** (cents / 1200.0)

    def statuses(results):
        return [r.status for r in results]

    N = 15  #confirm_frames used below

    # 1. Small wobble inside tolerance stays correct.
    live = [shifted(A4, random.uniform(-12, 12)) for _ in range(100)]
    assert set(statuses(evaluate_sequence(live, [A4] * 100, confirm_frames=N))) == {CORRECT}

    # 2. Sustained sharp (+50 cents): correct for the first N-1 frames, then sharp.
    live = [shifted(A4, 50)] * 40
    s = statuses(evaluate_sequence(live, [A4] * 40, confirm_frames=N))
    assert s[:N - 1] == [CORRECT] * (N - 1) and set(s[N - 1:]) == {SHARP}, s

    # 3. Sustained flat (-50 cents).
    live = [shifted(A4, -50)] * 40
    s = statuses(evaluate_sequence(live, [A4] * 40, confirm_frames=N))
    assert s[-1] == FLAT and s[0] == CORRECT, s

    # 4. A short blip (5 bad frames) never gets flagged.
    live = [A4] * 20 + [shifted(A4, 80)] * 5 + [A4] * 20
    assert SHARP not in statuses(evaluate_sequence(live, [A4] * 45, confirm_frames=N))

    # 5. Dropouts (NaN / 0) report no_pitch and don't break an in-progress streak.
    live = [shifted(A4, 60)] * 8 + [float("nan")] * 3 + [shifted(A4, 60)] * 10
    s = statuses(evaluate_sequence(live, [A4] * 21, confirm_frames=N))
    assert s[8:11] == [NO_PITCH] * 3 and s[-1] == SHARP, s

    # 6. Recovery: sharp, then back in tune -> returns to correct after recover_frames.
    live = [shifted(A4, 60)] * 30 + [A4] * 10
    s = statuses(evaluate_sequence(live, [A4] * 40, confirm_frames=N, recover_frames=4))
    assert s[29] == SHARP and s[32] == SHARP and s[33] == CORRECT, s

    # 7. Reference note change resets the verdict; rests are reported as rest.
    ref = [A4] * 30 + [0.0] * 3 + [523.25] * 10
    live = [shifted(A4, 60)] * 30 + [0.0] * 3 + [523.25] * 10
    s = statuses(evaluate_sequence(live, ref, confirm_frames=N))
    assert s[29] == SHARP and s[30:33] == [REST] * 3 and s[33] == CORRECT, s

    # 8. Octave errors: flagged by default, ignored with wrap_octaves=True.
    live = [A4 * 2] * 30
    assert statuses(evaluate_sequence(live, [A4] * 30, confirm_frames=N))[-1] == SHARP
    assert statuses(evaluate_sequence(live, [A4] * 30, confirm_frames=N, wrap_octaves=True))[-1] == CORRECT

    print("all self-tests passed")
