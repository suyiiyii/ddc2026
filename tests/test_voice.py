"""Voice: command construction offline; a TTS -> ASR round trip only with DDC_LIVE=1 (network, keys)."""

import os

import pytest

from ddc import voice


def test_record_command_per_platform(monkeypatch):
    monkeypatch.setattr(voice.platform, "system", lambda: "Linux")
    monkeypatch.setenv("DDC_AUDIO_IN", "plughw:1,0")
    cmd = voice.record_command()
    assert cmd[:2] == ["arecord", "-q"] and "plughw:1,0" in cmd and "16000" in cmd
    monkeypatch.setattr(voice.platform, "system", lambda: "Darwin")
    monkeypatch.delenv("DDC_AUDIO_IN")
    assert voice.record_command()[:1] == ["ffmpeg"] and ":0" in voice.record_command()


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv("DDC_TTS_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DDC_TTS_API_KEY"):
        voice.synthesize("你好")


@pytest.mark.skipif(not os.environ.get("DDC_LIVE"), reason="network round trip; set DDC_LIVE=1 and keys")
def test_tts_asr_round_trip():
    import io
    import wave

    wav = voice.synthesize("帮我把螺丝刀递给我")
    pcm = wave.open(io.BytesIO(wav)).readframes(10**9)
    text = voice.transcribe(pcm)
    assert "螺丝刀" in text


def test_pad_silence_appends_zeros():
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"\x01\x02" * 1600)
    with wave.open(io.BytesIO(voice.pad_silence(buf.getvalue(), 0.2))) as r:
        assert (r.getframerate(), r.getnchannels(), r.getsampwidth()) == (16000, 1, 2)
        frames = r.readframes(r.getnframes())
    assert frames[:3200] == b"\x01\x02" * 1600 and frames[3200:] == bytes(6400)
    assert voice.pad_silence(b"not a wav") == b"not a wav"


def test_recording_failure_is_loud(monkeypatch):
    monkeypatch.setattr(voice, "record_command", lambda: ["false"])
    rec = voice.Recording()
    with pytest.raises(RuntimeError, match="no audio"):
        rec.stop()
