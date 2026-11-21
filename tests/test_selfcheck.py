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


def test_judge_board():
    from ddc.selfcheck import judge_board

    assert judge_board("D-Robotics RDK S100", "6.1.158-rt58", (3, 10, 12), True)[0] == "PASS"
    assert "gs_usb" in judge_board("RDK X5", "6.1.83", (3, 10, 12), False)[1]
    assert judge_board("", "6.1", (3, 12, 0), True)[0] == "FAIL"
