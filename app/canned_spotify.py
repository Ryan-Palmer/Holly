"""Spotify for the evals: what's playing kept here, no account and no network, answering in the
real tool's words (app/spotify.py). The evals' Holly has no Spotify otherwise, so a scenario
about telling music from a video ("pause it", "turn it down", with one or both playing) gives
him this one: `install(holly)`, then set `.track` to have music playing."""

from __future__ import annotations

from . import context
from .spotify import SpotifyTool


class CannedSpotify:
    def __init__(self):
        self.track = ""  # what's on, if anything ("Once in a Lifetime by Talking Heads")
        self.playing = False
        self.volume = 50
        self.moved: list[int] = []  # each seek's seconds, back negative
        self.log: list[dict] = []

    def handle(self, args: dict, starting=None) -> str:
        self.log.append(dict(args))
        action = str(args.get("action") or "").strip().lower()
        query = " ".join(str(args.get("query") or "").split())
        if action == "play":
            self.track, self.playing = query or "your liked songs", True
            return f"Playing {self.track} on this PC."
        if action in ("queue",):
            return f"Queued {query}."
        if not self.track:
            # As app/spotify.py words them: a failure starts "Not done:"; what's playing is an answer.
            return {"volume": "Not done: nothing is playing on Spotify, so there's no volume to change.",
                    "next": "Not done: nothing is playing on Spotify, so there's nothing to skip.",
                    "previous": "Not done: nothing is playing on Spotify, so there's nothing to go back to.",
                    "now_playing": "Nothing is playing on Spotify.",
                    }.get(action, "Not done: nothing is playing on Spotify.")
        if action == "pause":
            if not self.playing:
                return "It's already paused."
            self.playing = False
            return "Paused."
        if action == "resume":
            if self.playing:
                return f"It's already playing: {self.track}."
            self.playing = True
            return "Playing again."
        if action in ("next", "previous"):
            return f"Now playing: {self.track} (the {'next' if action == 'next' else 'last'} one)."
        if action == "now_playing":
            return f"{'Playing' if self.playing else 'Paused'}: {self.track}, at volume {self.volume}%."
        if action == "volume":
            said = query.lower().rstrip("%")
            current = self.volume
            if said in ("up", "louder"):
                level = current + 10
            elif said in ("down", "quieter", "lower"):
                level = current - 10
            else:
                try:
                    level = round(float(said))
                except ValueError:
                    return ("Not done: the volume is as it was. It needs a number from 0 to 100, or 'up' or "
                            "'down'. Tell the crew it didn't change.")
            self.volume = max(0, min(100, level))
            return f"Volume {current}% -> {self.volume}%."
        if action == "seek":
            from .spotify import seek_seconds

            if (seconds := seek_seconds(query, args.get("_said"))) is None:
                return ("Not done: it needs how far, in seconds: '60' on, '-30' back. Tell the crew it didn't "
                        "move.")
            self.moved.append(seconds)
            return f"Moved {'back' if seconds < 0 else 'on'} {abs(seconds)} s in {self.track}."
        if action == "shuffle":
            return "Shuffle on."
        return f"Not done: there's no Spotify action '{action}'."


def install(holly) -> CannedSpotify:
    """Gives an evals Holly (built without Spotify) the Spotify tool, on this, where the real one
    goes: in his tools, in the order he'd have them, and its rules in his system prompt."""
    canned = CannedSpotify()
    holly.spotify = canned
    box = holly.toolbox
    tool = SpotifyTool(canned)
    at = next((i for i, t in enumerate(box.tools) if t.name == "research"), len(box.tools))
    box.tools.insert(at, tool)
    box.by_name[tool.name] = tool
    holly.tools = box.schemas()
    holly.background.tools = holly.tools
    cfg = holly.cfg.persona
    import tomllib

    with open(cfg.examples, "rb") as f:
        examples = tomllib.load(f).get("example", [])
    holly.convo.system_prompt = context.system_prompt(cfg.system_prompt.read_text(encoding="utf-8"), box.rules(),
                                                      examples, holly.convo.notes)
    return canned
