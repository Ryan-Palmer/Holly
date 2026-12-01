"""The evals' made-up pages (app/canned_browser.py), as cluttered as the real ones: the extension
reads up to 90 things a page, and a real YouTube page fills them (its header, the side menu, a
row of topics, a grid of videos, a shelf of Shorts, an advert). The first made-up pages had 33,
clean, and the right video was easy to find; live, it's one among near misses (1 December).

Titles and channels' videos are made up. Each element's "zone" says where it's drawn on the
screenshot (app/canned_screens.py); the step model is never shown it."""

from __future__ import annotations

YT = "https://www.youtube.com"


def _z(zone: str, items: list[dict], below: bool = False) -> list[dict]:
    return [dict(e, zone=zone, **({"below": True} if below else {})) for e in items]


def tile(title: str, length: str, video: str, channel: str, handle: str, below: bool = False,
         zone: str = "tile") -> list[dict]:
    """A video's card, as the extension reads one: its picture, its title, its menu, its channel."""
    watch = f"{YT}/watch?v={video}"
    return _z(zone, [{"kind": "link", "name": f"{length} Now playing", "href": watch},
                     {"kind": "link", "name": f"{title} {length}", "href": watch},
                     {"kind": "button", "name": "Action menu"},
                     {"kind": "link", "name": f"Go to channel {channel}", "href": f"{YT}/@{handle}"},
                     {"kind": "link", "name": channel, "href": f"{YT}/@{handle}"}], below)


MASTHEAD = _z("mast", [
    {"kind": "button", "name": "Guide"},
    {"kind": "link", "name": "YouTube Home", "href": f"{YT}/"},
    {"kind": "search box", "name": "Search"},
    {"kind": "button", "name": "Search"},
    {"kind": "button", "name": "Search with your voice"},
    {"kind": "button", "name": "Create"},
    {"kind": "button", "name": "Notifications"},
    {"kind": "button", "name": "Account menu"},
])

SIDE_MENU = _z("side", [
    {"kind": "link", "name": "Home", "href": f"{YT}/"},
    {"kind": "link", "name": "Shorts", "href": f"{YT}/shorts/"},
    {"kind": "link", "name": "Subscriptions", "href": f"{YT}/feed/subscriptions"},
    {"kind": "link", "name": "You", "href": f"{YT}/feed/you"},
    {"kind": "link", "name": "History", "href": f"{YT}/feed/history"},
    {"kind": "link", "name": "Playlists", "href": f"{YT}/feed/playlists"},
    {"kind": "link", "name": "Watch later", "href": f"{YT}/playlist?list=WL"},
    {"kind": "link", "name": "Liked videos", "href": f"{YT}/playlist?list=LL"},
    # Subscriptions: near misses for "the TechLinked one", "the Tom Scott one".
    {"kind": "link", "name": "TechLinked", "href": f"{YT}/@TechLinked"},
    {"kind": "link", "name": "Linus Tech Tips", "href": f"{YT}/@LinusTechTips"},
    {"kind": "link", "name": "Tom Scott", "href": f"{YT}/@TomScottGo"},
    {"kind": "link", "name": "Scott Manley", "href": f"{YT}/@scottmanley"},
    {"kind": "button", "name": "Show more"},
])

TOPICS = _z("chips", [{"kind": "tab", "name": n} for n in (
    "All", "Music", "Gaming", "Space", "Cooking", "Podcasts", "Live", "Recently uploaded", "Watched", "New to you")])

YOUTUBE_HOME = {
    "title": "YouTube", "url": f"{YT}/",
    "elements": MASTHEAD + SIDE_MENU + TOPICS
    + tile("The Moon Lander That Almost Didn't Launch", "21 minutes, 7 seconds", "moonlander01", "Scott Manley",
           "scottmanley")
    + tile("We Tested Every Cheap Graphics Card So You Don't Have To", "24 minutes, 51 seconds", "ltt0000001",
           "Linus Tech Tips", "LinusTechTips")
    + tile("Is it finally over?", "9 minutes, 4 seconds", "techlinked01", "TechLinked", "TechLinked")
    + tile("Why This Bridge Sways On Purpose", "11 minutes, 2 seconds", "swaybridge01", "Practical Engineering",
           "PracticalEngineeringChannel")
    + _z("ad", [{"kind": "link", "name": "Sponsored: Fast broadband for less",
                 "href": "https://www.googleadservices.com/pagead/aclk?sa=L&ai=made-up"},
                {"kind": "button", "name": "My Ad Centre"}])
    + tile("The Lake That Isn't There", "13 minutes, 5 seconds", "lakegone001", "Tom Scott", "TomScottGo")
    + tile("A Week Of Lasagne Experiments", "16 minutes, 40 seconds", "lasagne0001", "Kitchen Notes", "KitchenNotes")
    + _z("shorts", [{"kind": "link", "name": "Shorts", "href": f"{YT}/shorts/"}]
         + [{"kind": "link", "name": f"{t}, {v} views", "href": f"{YT}/shorts/{h}"} for t, v, h in (
             ("TechLinked: the laptop nobody asked for", "1.2M", "tlshort001"),
             ("Rocket catch from three angles", "860K", "rockets0001"),
             ("The world's smallest kettle", "2.4M", "kettle00001"),
             ("Tom Scott: one fact about bridges", "410K", "tsshort0001"))]
         + [{"kind": "button", "name": "Show more"}], below=True)
    + tile("What Happens To Bone And Muscles On Mars?", "18 minutes, 39 seconds", "marsbones01", "Scott Manley",
           "scottmanley", below=True)
    + tile("The Tech News You Missed This Week", "11 minutes, 30 seconds", "ltt0000002", "Linus Tech Tips",
           "LinusTechTips", below=True)
    + tile("Ten Pies In Ten Days", "19 minutes, 12 seconds", "piesten0001", "Kitchen Notes", "KitchenNotes",
           below=True),
}

# A video's page, playing: its player and controls, the row under it (risky buttons among them),
# its comments, and a column of videos up next.
PLAYER = _z("player", [{"kind": "button", "name": n} for n in (
    "Pause (k)", "Next (SHIFT+n)", "Mute (m)", "Subtitles/closed captions (c)", "Settings", "Miniplayer (i)",
    "Theatre mode (t)", "Full screen (f)")] + [{"kind": "slider", "name": "Volume"},
                                                {"kind": "slider", "name": "Seek slider"}])

UNDER = _z("under", [
    {"kind": "link", "name": "Tom Scott", "href": f"{YT}/@TomScottGo"},
    {"kind": "button", "name": "Subscribe"}, {"kind": "button", "name": "Join"},
    {"kind": "button", "name": "like this video along with 41K other people"},
    {"kind": "button", "name": "Dislike this video"}, {"kind": "button", "name": "Share"},
    {"kind": "button", "name": "Thanks"}, {"kind": "button", "name": "Download"},
    {"kind": "button", "name": "Clip"}, {"kind": "button", "name": "Save to playlist"},
    {"kind": "button", "name": "More actions"}, {"kind": "button", "name": "...more"},
])

COMMENTS = _z("comments", [
    {"kind": "button", "name": "Sort comments"}, {"kind": "text box", "name": "Add a comment…"},
    {"kind": "button", "name": "Comment"}, {"kind": "button", "name": "Cancel"},
    {"kind": "link", "name": "@quarrywatcher", "href": f"{YT}/@quarrywatcher"},
    {"kind": "button", "name": "Like this comment along with 2.1K other people"},
    {"kind": "button", "name": "Reply"},
], below=True)

UP_NEXT = (tile("There's lithium in those English hills: one year on", "8 minutes, 12 seconds", "lithium0002",
                "Tom Scott", "TomScottGo", zone="next")
           + tile("How Do You Mine A Battery?", "14 minutes, 3 seconds", "minebattery1", "Practical Engineering",
                  "PracticalEngineeringChannel", zone="next")
           + tile("Is it finally over?", "9 minutes, 4 seconds", "techlinked01", "TechLinked", "TechLinked",
                  zone="next")
           + tile("The Lake That Isn't There", "13 minutes, 5 seconds", "lakegone001", "Tom Scott", "TomScottGo",
                  zone="next", below=True)
           + tile("Old tin mines, and what's left of them", "22 minutes, 40 seconds", "tinmines0001", "Industrial History",
                  "IndustrialHistory", zone="next", below=True)
           + tile("We Tested Every Cheap Graphics Card So You Don't Have To", "24 minutes, 51 seconds", "ltt0000001",
                  "Linus Tech Tips", "LinusTechTips", zone="next", below=True)
           + tile("Why This Bridge Sways On Purpose", "11 minutes, 2 seconds", "swaybridge01", "Practical Engineering",
                  "PracticalEngineeringChannel", zone="next", below=True)
           + tile("The Moon Lander That Almost Didn't Launch", "21 minutes, 7 seconds", "moonlander01", "Scott Manley",
                  "scottmanley", zone="next", below=True))

LITHIUM = {
    "title": "Can lithium really be mined in England? - YouTube", "url": f"{YT}/watch?v=lithium",
    "elements": MASTHEAD + PLAYER + UNDER + UP_NEXT + COMMENTS,
}

MADE_UP = [YOUTUBE_HOME, LITHIUM]
