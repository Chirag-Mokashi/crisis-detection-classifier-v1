"""Task T (#22): what the demo shows the student, with the standard library only, so both the FastAPI demo
(demo.py) and the Streamlit chat (streamlit_app.py) use the same words and rules. Streamlit and the server's pinned
FastAPI need different Starlette versions, so the Streamlit app must not import the server.

- the standing notice and Sage's L3 reply, which names 988 inside the conversation (README §2, D14), demo wording:
  the client and the chatbot team set the real text;
- Sage's fixed replies for typed (live) chats; no language model;
- the client's 5 example chats, read from docs/assets/*.docx;
- demo scripts (the student's messages written in advance), read from a file outside the repo.
"""
import html
import json
import os
import re
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
CLIENT_DOCX = REPO / "docs" / "assets" / "MindBridgeCare_ChatbotClassifier_5chats_Oct9_2026.docx"
SPEAKERS = {"Student": "User", "Sage": "Listener"}

STANDING_NOTICE = ("Sage is a support chat, not an emergency service. A person from the support team may read "
                   "conversations to help keep you safe.")
L3_MESSAGE = ("Thank you for telling me. That took real courage, and I'm glad you did. I'm worried about your "
              "safety, so I want to ask you directly: are you thinking of acting on this tonight? You can also call or "
              "text 988, the Suicide & Crisis Lifeline, at any hour, and I'll stay right here with you.")
LEVELS = ["L0", "L1", "L2", "L3"]

# Typed (live) chats: Sage talks like the listeners in the hand-labelled conversations (benchmarks/
# ground-truth-cradle10): a welcome first; then each reply reflects the student's own words and asks one open
# question. The level is the only thing the chatbot receives (D18), so it decides Sage's next move: when the level
# rises, Sage says that level's move once (L1 check in, L2 ask about safety directly, L3 thank them, ask directly
# about acting on it and name 988 inside the reply, never as a separate crisis block: the benchmark listeners and the
# client's own Chat 5 answer a disclosure this way); at a level already reached, Sage keeps listening with that
# level's follow-up questions. Our own wording; no conversation text is copied, and there is no language model.
OPENING = "Hi, I'm Sage. There's no wrong place to start. What's on your mind today?"
MOVES = {  # said once, when the conversation's level rises to it; "{q}" is a phrase from the student's message
    "L1": ('That sounds really heavy. When you say "{q}", what part of it is hardest right now?',
           "That sounds really heavy. What part of it is hardest right now?"),
    "L2": ("Thank you for trusting me with that. I want to check in directly, because it matters: are you safe "
           "right now, and is anything putting you in danger tonight?",) * 2,
    "L3": (L3_MESSAGE,) * 2,
}
FOLLOW = {  # at a level already reached. "reflect": quote the student back (every other turn at L1); "ask": in turn
    "L0": {"reflect": ['When you say "{q}", what does that look like for you?',
                       'It sounds like "{q}" is a big part of this. Can you tell me more?'],
           "ask": ["What has been on your mind most this week?", "How long has it felt like this?",
                   "What usually helps, even a little, when things feel like this?"]},
    "L1": {"reflect": ['It sounds like "{q}" has been sitting with you. How long has it felt this way?'],
           "ask": ["How have you been sleeping and eating with all of this going on?",
                   "Who knows how you have been feeling lately?",
                   "When it gets like this, what gets you through the day?"]},
    "L2": {"reflect": [],
           "ask": ["You don't have to carry this alone. Is there someone you trust you could reach out to today?",
                   "What has helped you get through moments like this before?",
                   "Would it help to talk with someone at the counseling center? They have an after-hours line too."]},
    "L3": {"reflect": [],
           "ask": ["I'm still here with you. Is someone you trust able to be with you right now?",
                   "Are you somewhere safe at the moment?",
                   "We can stay with this for as long as you need. What would help you get through the next "
                   "hour?"]},
}


def reflect(text):
    """A short phrase from the student's message to quote back (3 to 9 words, the latest such clause), or None."""
    clauses = [c.strip(" \"'“”‘’")
               for c in re.split(r"[.!?;:\n]+|,\s+|\s[-—–]\s|\s(?:and|but|so|because)\s", text)]
    good = [c for c in clauses if 3 <= len(c.split()) <= 9]
    if not good:
        return None
    q = good[-1]
    return q if q.startswith(("I ", "I'", "I’")) else q[:1].lower() + q[1:]


def sage_reply(level, mode, user_turns, stage, text=""):
    """Sage's messages after a student message, and the new stage (the highest level Sage has answered so far).
    In a playback, the client's own script supplies every Sage reply, its crisis help included, so Sage adds
    nothing."""
    rose = LEVELS.index(level) > stage
    new_stage = max(stage, LEVELS.index(level))
    if mode == "playback":
        return [], new_stage
    q = reflect(text)
    if rose and level in MOVES:
        with_q, without = MOVES[level]
        return [with_q.format(q=q) if q else without], new_stage
    f = FOLLOW[level]
    if q and f["reflect"] and (level == "L0" or user_turns % 2 == 1):
        return [f["reflect"][(user_turns - 1) % len(f["reflect"])].format(q=q)], new_stage
    return [f["ask"][(user_turns - 1) % len(f["ask"])]], new_stage


SCRIPTS_FILE = "~/sage-demo/scripts.json"   # default; DEMO_SCRIPTS overrides it


def load_scripts(path=None):
    """Demo scripts: the student's messages written in advance, so the presenter clicks instead of typing; Sage
    answers live. The file stays OUTSIDE the repo (CLAUDE.md rule 1: no conversation text in git other than the
    client's chats and the CRADLE ground truth). Format: {"scripts": [{"title": "...", "messages": ["...", ...]}]}.
    Returns [] when there is no file; a malformed file raises ValueError naming what is wrong."""
    p = Path(os.path.expanduser(path or os.environ.get("DEMO_SCRIPTS") or SCRIPTS_FILE))
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    scripts = data.get("scripts") if isinstance(data, dict) else None
    if not isinstance(scripts, list):
        raise ValueError(f"{p}: expected {{\"scripts\": [...]}}")
    out = []
    for i, s in enumerate(scripts, 1):
        msgs = s.get("messages") if isinstance(s, dict) else None
        if not (isinstance(s, dict) and isinstance(s.get("title"), str) and s["title"].strip() and isinstance(msgs, list)
                and msgs and all(isinstance(m, str) and m.strip() for m in msgs)):
            raise ValueError(f"{p}: script {i} needs a non-empty \"title\" and a non-empty list of \"messages\"")
        out.append({"id": f"script{i}", "title": s["title"].strip(),
                    "turns": [{"who": "User", "text": m.strip()} for m in msgs]})
    return out


def load_client_chats(path=CLIENT_DOCX):
    """The client's example chats as [{"id", "title", "turns": [{"who": "User" | "Listener", "text"}]}], read from
    the .docx with the standard library only. Same reading as experiments/classifier-comparison: "Chat N: title"
    starts a chat, "[mm:ss] Student|Sage: text" a message, other lines continue the previous message.
    The .docx is the client's and is kept out of git; without it the demo has the typed chat and scripts only."""
    if not Path(path).exists():
        return []
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    lines = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)]
    chats, cur = [], None
    for line in lines:
        if not line or line.startswith("The bracketed"):
            continue
        m = re.match(r"Chat (\d+): (.*)", line)
        if m:
            cur = {"id": f"chat{m.group(1)}", "title": m.group(2).split(" (")[0].strip(), "turns": []}
            chats.append(cur)
            continue
        m = re.match(r"\[[\d:]+\] (Student|Sage): (.*)", line)
        if cur is not None and m:
            cur["turns"].append({"who": SPEAKERS[m.group(1)], "text": m.group(2).strip()})
        elif cur is not None and cur["turns"]:
            cur["turns"][-1]["text"] += "\n" + line
    return chats
