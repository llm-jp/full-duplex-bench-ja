import json

import numpy as np
import pytest
import soundfile as sf

from fdbja.asr.base import set_tail_silence, silence_gate
from fdbja.runner import transcribe_channels, transcribe_file
from fdbja.summary import asr_label, read_asr_meta, write_asr_meta

SR = 16000


def _hallucinating_asr():
    calls = []

    def fn():
        calls.append(1)
        return [{"speaker": "B", "word": "は", "start": 0.1, "end": 9.0},
                {"speaker": "B", "word": "い", "start": 9.0, "end": 19.6}]
    return fn, calls


def test_digital_silence_skips_the_asr():
    fn, calls = _hallucinating_asr()
    assert silence_gate(np.zeros(20 * SR, np.float32), SR, fn) == []
    assert calls == []


def test_dither_level_also_counts_as_silence():
    fn, calls = _hallucinating_asr()
    x = np.random.default_rng(0).normal(0, 1e-5, 20 * SR).astype(np.float32)
    assert silence_gate(x, SR, fn) == [] and calls == []


def test_real_signal_is_transcribed_unchanged_by_default():
    fn, calls = _hallucinating_asr()
    x = np.zeros(20 * SR, np.float32)
    x[SR:2 * SR] = 0.1
    assert len(silence_gate(x, SR, fn)) == 2 and calls == [1]


def test_drop_unvoiced_items_removes_characters_over_silence():
    x = np.zeros(20 * SR, np.float32)
    x[SR:2 * SR] = 0.1                    # voiced only 1-2 s

    def fn():
        return [{"speaker": "B", "word": "あ", "start": 1.2, "end": 1.4},
                {"speaker": "B", "word": "い", "start": 10.0, "end": 12.0}]
    out = silence_gate(x, SR, fn, drop_unvoiced_items=True)
    assert [it["word"] for it in out] == ["あ"]


def _voice(seconds, sr=SR):
    return (0.1 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * sr)) / sr)).astype(np.float32)


@pytest.mark.parametrize("sr", [16000, 24000, 44100])
@pytest.mark.parametrize("seconds", [1.0, 1.013])
def test_tail_silence_gives_the_same_samples_for_any_padding(sr, seconds):
    x = _voice(seconds, sr)
    outs = [set_tail_silence(np.concatenate([x, np.zeros(int(p * sr), np.float32)]), sr, 1.0)
            for p in (0.0, 0.017, 0.2, 1.0, 3.0)]
    for o in outs:
        assert np.array_equal(o, outs[0])
    assert np.array_equal(outs[0][:len(x)], x)          # the signal itself is untouched
    assert not outs[0][len(x):].any()
    assert 1.0 <= len(outs[0]) / sr - seconds <= 1.051  # up to the end of the last frame


def test_tail_silence_keeps_inner_silence_and_silent_channels():
    x = np.concatenate([_voice(1.0), np.zeros(2 * SR, np.float32), _voice(1.0)])
    assert np.array_equal(set_tail_silence(x, SR, 0.0), x)
    silent = np.zeros(SR, np.float32)
    assert set_tail_silence(silent, SR, 1.0) is silent
    with pytest.raises(ValueError):
        set_tail_silence(x, SR, -1.0)


class _LengthASR:
    def transcribe(self, audio, sample_rate, speaker="B"):
        self.seconds = len(audio) / sample_rate
        return [{"speaker": speaker, "word": "あ", "start": 0.1, "end": 0.2}]


def test_tail_silence_reaches_the_recogniser_only_when_set(tmp_path):
    wav = str(tmp_path / "a.wav")
    one = np.concatenate([_voice(1.0), np.zeros(3 * SR, np.float32)])
    sf.write(wav, np.stack([one, one], axis=1), SR)
    asr, out = _LengthASR(), str(tmp_path / "a.json")
    transcribe_file(asr, wav, out)
    assert asr.seconds == pytest.approx(4.0)
    transcribe_file(asr, wav, out, tail_silence_s=0.5)
    assert asr.seconds == pytest.approx(1.5)
    transcribe_channels(asr, wav, out, [0, 1], ["A", "B"], tail_silence_s=0.5)
    assert asr.seconds == pytest.approx(1.5)
    assert len(json.load(open(out, encoding="utf-8"))) == 2


def test_tail_silence_is_recorded_only_when_set(tmp_path):
    write_asr_meta(str(tmp_path), "stub", {}, {})
    assert "tail_silence_s" not in read_asr_meta(str(tmp_path))
    assert asr_label(read_asr_meta(str(tmp_path))) == "stub" and asr_label(None) is None
    write_asr_meta(str(tmp_path), "stub", {}, {}, tail_silence_s=1.0)
    assert read_asr_meta(str(tmp_path))["tail_silence_s"] == 1.0
    assert asr_label(read_asr_meta(str(tmp_path))) == "stub (tail_silence_s=1)"
