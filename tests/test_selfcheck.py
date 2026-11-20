import json
import uuid

from ddc import selfcheck

from .fake_piper import FakePiperX


def _link(flags, bitrate):
    return json.dumps([{"ifname": "can0", "flags": flags, "linkinfo": {"info_data": {"bittiming": {"bitrate": bitrate}}}}])


def test_parse_can_link():
    assert selfcheck.parse_can_link(_link(["NOARP", "UP", "LOWER_UP"], 1_000_000))[0] == "PASS"
    assert selfcheck.parse_can_link(_link(["NOARP"], 1_000_000))[0] == "FAIL"
    assert "bitrate 500000" in selfcheck.parse_can_link(_link(["UP"], 500_000))[1]
    assert selfcheck.parse_can_link("[]")[0] == "FAIL"


def test_check_arm_reads_without_enabling(monkeypatch):
    channel = f"ddc_{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("DDC_CAN_INTERFACE", "virtual")
    with FakePiperX(channel) as fw:
        status, detail = selfcheck.check_arm(channel)
        assert status == "PASS", detail
        assert "v188" in detail and not fw.enabled


def test_main_reports_failures(monkeypatch, capsys):
    monkeypatch.delenv("DDC_VLM_BASE_URL", raising=False)
    assert selfcheck.main(["--only", "imports,llm"]) == 1
    out = capsys.readouterr().out
    assert "[PASS] imports" in out and "[FAIL] llm" in out
