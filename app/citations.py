"""His notes citing the archive rows they came from (cfg.recall.cite_notes).

A note is a paraphrase: "Friday 4 December: the boiler man's coming". Asked what was
said about the boiler, recall can do better with the crew's own words, so each note
ends with the archive rows it came from, "[r12 r15]", and recall fetches them
(Archive.recall, with quote_turns).

The rows don't exist yet when the notes are written: the fold (app/memory.py) runs
first, and the exchanges are archived only once it's done (Conversation.apply_compaction).
So the transcript's exchanges are labelled [n1], [n2]... (Conversation.exchanges,
`labelled`), the notes cite those, and once archived, `resolve` turns each label into
its row. A note kept from before keeps its rows: in code, should the model drop them.
Every tag is hidden from Holly (`strip`): his system prompt, recall's judge.
"""

from __future__ import annotations

import re

# A tag at a note's end, or anywhere: "[r12 r15]", "[n3, n7]". Not "[Sunday 22 November 2026]".
TAG = re.compile(r"[ \t]*\[\s*((?:[rn]\d+)(?:[\s,]+[rn]\d+)*)\s*\]")
_ID = re.compile(r"([rn])(\d+)")


def label(i: int) -> str:
    """The label of the transcript's ith exchange (from 0), as the fold sees it."""
    return f"[n{i + 1}]"


def strip(notes: str) -> str:
    """The notes without their tags: as Holly, and recall's judge, read them."""
    return TAG.sub("", notes) if "[" in notes else notes


def _ids(line: str) -> list[tuple[str, int]]:
    return [(kind, int(n)) for m in TAG.finditer(line) for kind, n in _ID.findall(m.group(1))]


def cited(notes: str) -> list[tuple[str, list[int]]]:
    """Each line of the notes, without its tags, and the archive rows it cites."""
    return [(strip(line), [n for kind, n in _ids(line) if kind == "r"]) for line in notes.splitlines()]


def _key(line: str) -> str:
    return " ".join(strip(line).lower().split())


def resolve(notes: str, rowids: list[int], earlier: str = "") -> str:
    """The fold's notes with its labels made rows: [n3] the third exchange's row in
    `rowids` (Archive.add's). A row is kept only if it's one of those or one the
    `earlier` notes cited: anything else (a label past the end, a row it made up) goes.
    A line kept word for word from `earlier` keeps its rows, whatever tags it has now."""
    known = {n for _, ids in cited(earlier) for n in ids}
    before = {}
    for line, ids in cited(earlier):
        if ids:
            before.setdefault(_key(line), ids)
    out = []
    for line in notes.splitlines():
        ids = []
        for kind, n in _ids(line):
            row = (rowids[n - 1] if 1 <= n <= len(rowids) else None) if kind == "n" else (n if n in known else None)
            if row is not None and row not in ids:
                ids.append(row)
        text = strip(line).rstrip()
        ids += [n for n in before.get(_key(line), []) if n not in ids]
        out.append(f"{text} [{' '.join(f'r{n}' for n in ids)}]" if ids and text.strip() else text)
    return "\n".join(out)
