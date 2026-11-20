import datetime as dt

from ddc.memory import TZ, AlldayrecMemory


def rows_for(day, *items):
    return [{"start": f"{day}T{t}.000", "speaker": who, "text": text} for t, who, text in items]


def make(now, data, **kw):
    calls = []

    def fetch(path, params):
        calls.append(params["date"])
        return data.get(params["date"], [])

    return AlldayrecMemory("http://x", "t", fetch=fetch, now=lambda: now, **kw), calls


def test_only_the_window_is_returned():
    now = dt.datetime(2026, 12, 5, 15, 0, tzinfo=TZ)
    data = {"2026-12-05": rows_for("2026-12-05", ("14:00:00", "我", "早上的事"), ("14:40:00", "我", "螺丝刀放左边盒子"), ("14:59:00", "S1", "焊好了"))}
    mem, calls = make(now, data)
    out = mem("螺丝刀放哪了")
    assert "螺丝刀放左边盒子" in out and "焊好了" in out and "早上的事" not in out
    assert calls == ["2026-12-05"]


def test_window_across_midnight_reads_both_days():
    now = dt.datetime(2026, 12, 6, 0, 10, tzinfo=TZ)
    data = {"2026-12-05": rows_for("2026-12-05", ("23:50:00", "我", "昨晚最后一句")), "2026-12-06": rows_for("2026-12-06", ("00:05:00", "我", "今天第一句"))}
    mem, calls = make(now, data)
    out = mem("")
    assert calls == ["2026-12-05", "2026-12-06"]
    assert out.index("昨晚最后一句") < out.index("今天第一句")


def test_empty_and_truncation():
    now = dt.datetime(2026, 12, 5, 15, 0, tzinfo=TZ)
    mem, _ = make(now, {})
    assert "没有对话记录" in mem("")
    many = rows_for("2026-12-05", *[(f"14:{m:02d}:00", "我", f"第{m}句" + "啊" * 50) for m in range(31, 60)])
    mem, _ = make(now, {"2026-12-05": many}, max_chars=300)
    out = mem("")
    assert "第59句" in out and "第31句" not in out and len(out) < 500
