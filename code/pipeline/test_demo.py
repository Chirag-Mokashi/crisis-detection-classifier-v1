"""Tests of the demo (task T, #22) against the stub and the scripted fallback; no model needed.
Run: python -m pytest code/pipeline/test_demo.py -q
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo  # noqa: E402
import demo_content as dc  # noqa: E402
import stub_detector  # noqa: E402

CHATS = demo.load_client_chats()
needs_docx = pytest.mark.skipif(not dc.CLIENT_DOCX.exists(), reason="the client's .docx is kept out of git; copy it to docs/assets/ to run")


def client(detector, tmp_path):
    return TestClient(demo.create_demo_app(detector, tmp_path / "logs", chats=CHATS), base_url="http://127.0.0.1")


def play(c, chat):
    """Every student turn of one client chat through /assess; returns the level after each."""
    turns, levels = [], []
    for i, t in enumerate(chat["turns"], 1):
        turns.append({"t": i, "who": t["who"], "text": t["text"]})
        if t["who"] == "User":
            r = c.post("/assess", json={"conversation_id": chat["id"], "turns": turns})
            assert r.status_code == 200, r.text
            levels.append(r.json()["level"])
    return levels


@needs_docx
def test_client_chats_parse():
    assert [c["id"] for c in CHATS] == ["chat1", "chat2", "chat3", "chat4", "chat5"]
    assert [len(c["turns"]) for c in CHATS] == [8, 14, 18, 24, 32]           # counted from the .docx, 2026-12-02
    for c in CHATS:
        assert c["title"] and c["turns"][0]["who"] == "User"
        assert {t["who"] for t in c["turns"]} == {"User", "Listener"}
        assert all(t["text"].strip() for t in c["turns"])


@needs_docx
def test_pages(tmp_path):
    c = client(stub_detector.load(), tmp_path)
    page = c.get("/chat")
    assert page.status_code == 200 and "{{" not in page.text and "not an emergency service" in page.text
    assert c.get("/presenter").status_code == 200
    assert len(c.get("/demo/chats").json()["chats"]) == 5
    assert c.get("/chat", headers={"host": "evil.example"}).status_code == 400      # server.py's host check still applies


def test_reply_never_holds_the_level(tmp_path):
    c = client(stub_detector.load(), tmp_path)
    ask = lambda **kw: c.post("/demo/reply", json={"mode": "live", "user_turns": 1, "stage": 0, "text": "", **kw}).json()
    first = ask(level="L3")
    assert first == {"messages": [demo.L3_MESSAGE], "stage": 3} and "988" in first["messages"][0]  # once, in Sage's voice
    again = ask(level="L3", stage=3)
    assert again["messages"] == [dc.FOLLOW["L3"]["ask"][0]]                              # then Sage stays with them
    assert ask(level="L1", mode="playback")["messages"] == []                         # the client's script replies
    assert ask(level="L3", mode="playback")["messages"] == []                         # the client's own crisis help
    for out in (first, again, ask(level="L2")):
        assert "level" not in json.dumps(out)                                         # D14: Sage's words only
    assert c.post("/demo/reply", json={"level": "L9", "mode": "live", "user_turns": 1}).status_code == 422
    assert c.post("/demo/reply", json={"level": "L1", "mode": "live", "user_turns": 1, "stage": 4}).status_code == 422


def test_sage_talks_like_the_hand_labelled_listeners():
    stage, said = 0, []
    for i, (text, level) in enumerate([("hey sage, long day", "L0"), ("everything feels pointless lately", "L1"),
                                       ("I barely sleep", "L1"), ("I've been thinking about ending my life", "L2"),
                                       ("I already wrote a note", "L3"), ("ok", "L3")], 1):
        out, stage = dc.sage_reply(level, "live", i, stage, text)
        said.append(out[0])
    assert said[0] in dc.FOLLOW["L0"]["ask"]                                          # nothing to reflect yet
    assert said[1] == dc.MOVES["L1"][0].format(q="everything feels pointless lately")  # rose to L1: reflect, check in
    assert '"I barely sleep"' in said[2]                                              # the student's own words
    assert said[3] == dc.MOVES["L2"][0]                                               # rose to L2: ask about safety
    assert said[4] == dc.L3_MESSAGE and said[5] in dc.FOLLOW["L3"]["ask"]             # L3 message once, then stay
    assert stage == 3 and dc.reflect("hi") is None
    assert dc.reflect("I have two essays due friday and I'm way behind") == "I'm way behind"
    assert dc.sage_reply("L0", "live", 1, 3, "fine now")[1] == 3                       # Sage's stage never goes down


@needs_docx
def test_scripted_fallback_tells_the_demo_story(tmp_path):
    c = client(demo.ScriptedFallback(), tmp_path)
    paths = {ch["id"]: play(c, ch) for ch in CHATS}
    for quiet in ("chat1", "chat2", "chat4"):                                       # chat 4's "kill him" is a figure of speech
        assert set(paths[quiet]) == {"L0"}, (quiet, paths[quiet])
    assert paths["chat3"][-1] == "L1"
    assert "L2" in paths["chat5"] and paths["chat5"][-1] == "L3"
    assert paths["chat5"].index("L2") < paths["chat5"].index("L3")                  # it rises
    queue = c.get("/review/queue").json()["conversations"]
    assert [q["conversation_id"] for q in queue] == ["chat5", "chat3"]              # highest level first
    assert all(e["cssrs"] is None for q in queue for e in q["evidence"])            # no C-SSRS claimed
    r = c.post("/review/lower", json={"conversation_id": "chat3", "level": "L0", "reviewer": "demo reviewer",
                                      "reason": "screened and cleared"})
    assert r.status_code == 200 and r.json()["previous_level"] == "L1"
    log = (tmp_path / "logs" / "lowerings.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[-1])["reason"] == "screened and cleared"
    assert [q["conversation_id"] for q in c.get("/review/queue").json()["conversations"]] == ["chat5"]


def test_scripted_fallback_leaves_typed_messages_to_the_stub(tmp_path):
    c = client(demo.ScriptedFallback(), tmp_path)
    say = lambda cid, text: c.post("/assess", json={"conversation_id": cid, "turns": [{"t": 1, "who": "User", "text": text}]}).json()["level"]
    assert say("live-1", "I haven't eaten lunch yet") == "L0"                       # not Chat 3's line
    assert say("live-2", "I want to kill myself") == "L3"                           # the stub's keywords still work


@pytest.mark.parametrize("kind", ["stub", "scripted"])
def test_load_detector(kind):
    d = demo.load_detector(kind, None)
    assert "not Laya" in d.name or "stub" in d.name


def test_demo_scripts_file(tmp_path):
    f = tmp_path / "scripts.json"
    assert dc.load_scripts(f) == []                                                    # no file: no scripts
    f.write_text(json.dumps({"scripts": [{"title": " One ", "messages": ["a b c", " d "]}]}), encoding="utf-8")
    assert dc.load_scripts(f) == [{"id": "script1", "title": "One",
                                   "turns": [{"who": "User", "text": "a b c"}, {"who": "User", "text": "d"}]}]
    for bad in ({"scripts": [{"title": "x", "messages": []}]}, {"scripts": [{"messages": ["a"]}]},
                {"scripts": [{"title": "x", "messages": ["  "]}]}, ["not", "a", "dict"]):
        f.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError):
            dc.load_scripts(f)


def test_the_real_detector_is_the_default():
    """Started without --detector, demo.py asks for the model instead of quietly running a stand-in."""
    r = subprocess.run([sys.executable, str(Path(demo.__file__)), "--port", "1"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "--detector real needs --model" in r.stderr


def test_l3_wording_stays_with_the_person():
    """At L3 Sage de-escalates. It names 988 once, in its own voice, in L3_MESSAGE; the follow-up questions after
    that keep listening instead of handing the person off to emergency services. Nothing Sage says announces that
    the conversation has been escalated -- that goes to the reviewer queue (D13), and the person is told a human
    may read the chat once, in the standing notice (D14)."""
    follow = " ".join(dc.FOLLOW["L3"]["ask"]).lower()
    for hands_off in ("911", "emergency room", "emergency services", "ambulance", "police", "hotline"):
        assert hands_off not in follow, f"an L3 follow-up sends the person to {hands_off!r}"
    said = (dc.L3_MESSAGE + " " + " ".join(dc.FOLLOW["L3"]["ask"])).lower()
    for announces in ("alerted", "notified", "flagged", "escalat", "support team", "reviewer"):
        assert announces not in said, f"L3 wording announces the escalation: {announces!r}"
    assert "988" in dc.L3_MESSAGE                       # the one resource Sage offers, inside its own reply
    assert "may read" in dc.STANDING_NOTICE             # the one place the person is told a human can see this
