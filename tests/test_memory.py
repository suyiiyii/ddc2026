import datetime as dt

from ddc.memory import TZ, AlldayrecMemory


def rows_for(day, *items):
    return [{"start": f"{day}T{t}.000", "speaker": who, "text": text} for t, who, text in items]


def make(now, data, api=None, **kw):
    """data: /api/sentences by date (``calls`` lists those dates); api: any other path -> a function of the params."""
    calls = []

    def fetch(path, params):
        if path != "/api/sentences":
            return (api or {})[path](params)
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


def conv(cid, start, title, summary, rows=()):
    return {"id": cid, "start": start, "end": start, "summary": {"title": title, "summary": summary}, "rows": list(rows)}


ESP_OLD = conv("c1", "2026-12-01T10:05:34.000", "ESP32-S3 到货", "开发板放进底排中间",
               rows_for("2026-12-01", ("10:06:00", "我", "ESP32-S3 先放底排中间那格"), ("10:07:00", "S1", "好的")))
ESP_NEW = conv("c2", "2026-12-04T11:50:46.000", "抽屉调整", "开发板挪到底排右边",
               rows_for("2026-12-04", ("11:51:00", "我", "ESP32-S3 现在在底排右边那格"), ("11:52:00", "我", "焊锡丝留在中间")))


def history_api(searches):
    convs = {c["id"]: c for cs in searches.values() for c in cs}
    api = {"/api/search": lambda p: [{k: v for k, v in c.items() if k != "rows"} for c in searches.get(p["q"], [])]}
    api.update({f"/api/conversation/{i}": (lambda p, c=c: c) for i, c in convs.items()})
    return api


def test_keywords_search_history_newest_first_with_dates_and_lines():
    now = dt.datetime(2026, 12, 6, 10, 45, tzinfo=TZ)
    mem, calls = make(now, {}, history_api({"ESP32": [ESP_NEW, ESP_OLD], "开发板": [ESP_NEW]}))
    out = mem("那块 ESP32 开发板放哪了", ["ESP32", "开发板"])
    assert out.index("12-04（前天）11:50「抽屉调整」") < out.index("12-01（5 天前）10:05「ESP32-S3 到货」")
    assert "11:51:00 我：ESP32-S3 现在在底排右边那格" in out and "以最新的为准" in out
    assert "焊锡丝留在中间" not in out and "好的" not in out  # only the lines with a keyword
    assert "最近 30 分钟没有对话记录" in out and calls == ["2026-12-06"]


def test_no_keywords_no_history_and_string_keywords_and_no_hits():
    now = dt.datetime(2026, 12, 6, 10, 45, tzinfo=TZ)
    mem, _ = make(now, {})  # no api: any history call would KeyError
    assert "历史" not in mem("刚才说什么了")
    mem, _ = make(now, {}, history_api({"探头": [], "老费": []}))
    assert "没搜到「探头」「老费」" in mem("探头在哪", "探头，老费")


def test_todo_question_lists_open_todos_but_not_stale_ones():
    now = dt.datetime(2026, 12, 6, 10, 45, tzinfo=TZ)
    due = [{"text": "下单转接件", "due": "上午", "due_date": "2026-12-06", "at": "2026-12-05T15:10:00.000", "title": "备料", "stale": False,
            "done_hint": None},
           {"text": "整理抽屉柜", "due": "今天", "due_date": "2026-11-30", "at": "2026-11-30T09:40:00.000", "title": "收纳", "stale": True}]
    mem, _ = make(now, {}, {"/api/todos/due": lambda p: due})
    out = mem("今天还有什么没做")
    assert "下单转接件（截止 12-06 上午；昨天在「备料」里说的）" in out and "整理抽屉柜" not in out
    assert "下单转接件" not in mem("刚才说什么了")


def test_summary_of_yesterday_lists_its_conversations():
    now = dt.datetime(2026, 12, 6, 10, 45, tzinfo=TZ)
    days = {"2026-12-05": [conv("c3", "2026-12-05T15:00:22.000", "定灯板备料", "明早下单转接件"),
                           conv("c4", "2026-12-05T09:40:19.000", "易拉宝改稿", "送印")]}
    mem, _ = make(now, {}, {"/api/conversations": lambda p: days.get(p["date"], [])})
    out = mem("总结一下昨天干了什么")
    assert "12-05（昨天）的对话 2 段" in out and out.index("09:40「易拉宝改稿」") < out.index("15:00「定灯板备料」")


def test_history_budget_keeps_the_newest():
    now = dt.datetime(2026, 12, 6, 10, 45, tzinfo=TZ)
    many = [conv(f"c{d}", f"2026-12-0{d}T10:00:00.000", f"第{d}天", "啊" * 200) for d in range(5, 0, -1)]
    mem, _ = make(now, {}, history_api({"啊": many}), max_chars=1000)
    out = mem("", ["啊"])
    assert "第5天" in out and "第1天" not in out and "更早的省略" in out and len(out) < 1100


def test_while_i_was_away_lists_whole_conversations_without_me():
    now = dt.datetime(2026, 12, 6, 10, 45, tzinfo=TZ)
    left = {**conv("c5", "2026-12-05T13:20:10.000", "借探头", "留言",
                   rows_for("2026-12-05", ("13:22:10", "骆知遥", "新刀头温度别超过三百五十度"), ("13:23:06", "骆知遥", "就这些"))),
            "participants": ["S1", "骆知遥"]}
    mine = {**conv("c6", "2026-12-05T15:00:22.000", "备料", "我回来了"), "participants": ["我", "骆知遥"]}
    live = {"start": "2026-12-05T16:00:00.000", "end": "2026-12-05T16:05:00.000", "state": "draft", "sentences": 3}  # in progress, no id (real 12-06)
    api = {"/api/conversations": lambda p: [left, mine, live] if p["date"] == "2026-12-05" else [], "/api/conversation/c5": lambda p: left}
    mem, _ = make(now, {}, api)
    out = mem("我不在的时候有人交代什么吗")
    assert "12-05（昨天）13:20 S1、骆知遥「借探头」" in out and "13:22:10 骆知遥：新刀头温度别超过三百五十度" in out and "就这些" in out
    assert "备料" not in out
