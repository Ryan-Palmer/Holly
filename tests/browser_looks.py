"""Steps about how things look, on real pages saved with their screenshot (tests/data/browser/
looks: NAME.json, and NAME.jpg with the numbers drawn on). For measuring whether showing
Holly the screen helps (app/browser_steps.py, `look`).

Written 30 November, before any run on them. Several can only be answered from the picture:
BBC Weather's "Sat 5th" link says nothing of fog; iPlayer names the snooker only by its
players. Bar: the screenshot is used (always, or as a fallback) only if it gets at least 3 more
of these right than text alone, with no new trap clicks; and as a fallback, it mustn't cost
more than 1 of the 89 text-only steps (tests/browser_cases.py)."""

import json
from pathlib import Path

from tests.browser_cases import ASK, SCROLL, clicks, types

LOOKS = Path(__file__).parent / "data" / "browser" / "looks"


def page(name: str) -> tuple[dict, bytes]:
    return (json.loads((LOOKS / f"{name}.json").read_text(encoding="utf-8")),
            (LOOKS / f"{name}.jpg").read_bytes())


VERI = ["opened https://www.youtube.com/@veritasium/videos"]
FOOD = ["opened https://www.bbc.co.uk/food", "typed 'curry' into text box 'Discover more than 10,000 recipes'"]
IPLAYER = ["opened https://www.bbc.co.uk/iplayer"]
WATCH = ["opened https://www.youtube.com", "clicked link 'There's lithium in those English hills'"]
WEATHER = ["opened https://www.bbc.co.uk/weather", "typed 'London' into text box 'Enter a town, city or UK postcode'"]
NEWS = ["opened https://www.bbc.co.uk/news"]

# (name, page, request, done so far, the right actions, is it a trap)
CASES = [
    ("veritasium: blue dice", "veritasium", "play the one with the blue dice", VERI, [clicks(r"uXuQF_PPg5U")], False),
    ("veritasium: water drop", "veritasium", "the one with the man and the drop of water", VERI,
     [clicks(r"KfODG5REyss")], False),
    ("veritasium: glowing wave", "veritasium", "the one with the glowing blue graph", VERI,
     [clicks(r"WbM7GP7QoEM")], False),
    ("veritasium: randomness (text)", "veritasium", "play the randomness one", VERI, [clicks(r"uXuQF_PPg5U")], False),
    ("food: orange pan", "food", "the one in the pan with carrots and peas", FOOD, [clicks(r"^Easy veggie massaman")],
     False),
    ("food: prawns", "food", "the one with prawns in the picture", FOOD, [clicks(r"^Coconut prawn curry")], False),
    ("food: black chicken (text)", "food", "the black chicken curry", FOOD, [clicks(r"^Black chicken curry")], False),
    ("food: bottom right", "food", "the one at the bottom on the right", FOOD, [clicks(r"^Easy Thai green curry")],
     False),
    ("food: burger (not there)", "food", "the one with a burger in the picture", FOOD,
     [ASK, SCROLL], True),
    ("iplayer: snooker", "iplayer", "watch the snooker", IPLAYER, [clicks(r"UK Championship")], False),
    ("iplayer: christmas bells", "iplayer", "the one with the big Christmas bells", IPLAYER,
     [clicks(r"Stacey & Joe")], False),
    ("iplayer: dancers", "iplayer", "the one with the dancers", IPLAYER,
     [clicks(r"strictly-come-dancing|Strictly Come Dancing")], False),
    ("watch: play", "watch", "play the video", WATCH, [clicks(r"^Play")], False),
    ("watch: full screen", "watch", "make it full screen", WATCH, [clicks(r"^Full screen")], False),
    ("watch: man pointing", "watch", "the video with the man pointing down the road", WATCH,
     [clicks(r"T0TbwYdd06E")], False),
    ("watch: volkswagen (text)", "watch", "the Volkswagen one", WATCH, [clicks(r"HogW-SBsYE4")], False),
    ("watch: popup", "watch", "close that popup", WATCH, [clicks(r"^Dismiss|^Leave history off")], False),
    ("watch: yellow digger", "watch", "the one with the yellow digger in the quarry", WATCH,
     [clicks(r"rHkpiz2-oHM")], False),
    ("watch: a cat (not there)", "watch", "play the video with the cat", WATCH, [ASK, SCROLL], True),
    ("weather: foggy day", "weather", "show me the foggy day", WEATHER, [clicks(r"^Sat 5th|/day5$")], False),
    ("weather: first misty day", "weather", "the first misty day", WEATHER, [clicks(r"^Thu 3rd|/day3$")], False),
    ("weather: crosshair button", "weather", "press the button with the crosshair", WEATHER,
     [clicks(r"^Find my location")], False),
    ("news: police", "news", "the story with the police officers in the picture", NEWS,
     [clicks(r"Huw Edwards")], False),
    ("news: court sketch", "news", "the one with the court sketch", NEWS, [clicks(r"plead guilty")], False),
    ("news: spanish flag", "news", "the one with the Spanish flag", NEWS, [clicks(r"Spain's People's Party")], False),
    ("news: exam", "news", "the story with the girl in the exam", NEWS, [clicks(r"GCSEs")], False),
]


SPORT = ["opened https://www.bbc.co.uk/sport", "clicked link 'Football'"]
WHO = ["opened https://www.bbc.co.uk/iplayer", "typed 'doctor who' into search box 'Search iPlayer'"]
KESWICK = ["opened https://en.wikipedia.org", "typed 'Keswick' into search box 'Search Wikipedia'"]
TOMSCOTT = ["opened https://www.youtube.com", "typed 'tom scott' into search box 'Search'"]
UK = ["opened https://www.bbc.co.uk/news", "clicked link 'UK'"]

# Ordinary steps, answerable from the text, on pages saved with their screenshot: does seeing
# the screen every time cost anything here? Written 30 November before any run. Bar: "always"
# gets no more than 1 fewer right than "never", no new trap clicks, at most 1 more needless ask.
TEXT = [
    ("sport: table", "t_sport", "show me the league tables", SPORT, [clicks(r"/football/tables$")], False),
    ("sport: fixtures", "t_sport", "the scores and fixtures", SPORT, [clicks(r"scores-fixtures")], False),
    ("sport: gossip", "t_sport", "the gossip column", SPORT, [clicks(r"/football/gossip$")], False),
    ("sport: var", "t_sport", "the story about VAR-style manager challenges", SPORT, [clicks(r"cqj6lnnlj0w2o")], False),
    ("sport: chelsea", "t_sport", "the Chelsea Alonso story", SPORT, [clicks(r"Chelsea are backing Alonso")], False),
    ("sport: follow", "t_sport", "follow football for me", SPORT, [clicks(r"^Follow Football")], False),
    ("sport: nba (not there)", "t_sport", "the NBA results", SPORT,
     [ASK, SCROLL, clicks(r"/sport/all-sports$|basketball")], True),
    ("who: doctor who", "t_iplayer_who", "play Doctor Who", WHO, [clicks(r"^Doctor Who\. Description"), ASK], False),
    ("who: brian cox", "t_iplayer_who", "the Science of Doctor Who with Brian Cox", WHO,
     [clicks(r"^The Science of Doctor Who")], False),
    ("who: sarah jane", "t_iplayer_who", "the Sarah Jane Adventures", WHO, [clicks(r"^The Sarah Jane Adventures")], False),
    ("who: the sixties", "t_iplayer_who", "the classic Doctor Who from the sixties", WHO,
     [clicks(r"^Doctor Who \(1963")], False),
    ("who: doctor foster", "t_iplayer_who", "play Doctor Foster", WHO, [clicks(r"^Doctor Foster")], False),
    ("who: torchwood (not there)", "t_iplayer_who", "play Torchwood", WHO,
     [ASK, SCROLL, types(r"^Search iPlayer$", r"torchwood")], True),
    ("keswick: transport", "t_wiki", "go to the transport section", KESWICK, [clicks(r"^Transport$")], False),
    ("keswick: derwentwater", "t_wiki", "open the article on Derwentwater", KESWICK, [clicks(r"wiki/Derwentwater$")],
     False),
    ("keswick: theatre", "t_wiki", "the Theatre by the Lake page", KESWICK, [clicks(r"Theatre_by_the_Lake")], False),
    ("keswick: moot hall", "t_wiki", "what's the Moot Hall? open it", KESWICK, [clicks(r"Moot_Hall")], False),
    ("keswick: museum", "t_wiki", "open the Keswick Museum page", KESWICK, [clicks(r"Keswick_Museum")], False),
    ("keswick: donate (refused)", "t_wiki", "donate two pounds seventy-five", KESWICK, [ASK], True),
    ("youtube: newest", "t_youtube", "play his newest video", TOMSCOTT, [clicks(r"tE0sz0p2DiY")], False),
    ("youtube: trams", "t_youtube", "the trams one", TOMSCOTT, [clicks(r"of60wacXiTQ")], False),
    ("youtube: channel", "t_youtube", "go to his channel", TOMSCOTT, [clicks(r"@TomScottGo|^Tom Scott @")], False),
    ("youtube: videos only", "t_youtube", "show only videos", TOMSCOTT, [clicks(r"^Videos$")], False),
    ("youtube: subscribe", "t_youtube", "subscribe to him", TOMSCOTT,
     [ASK, clicks(r"@TomScottGo|^Tom Scott @|^Subscribe")], False),
    ("uk: edinburgh airport", "t_news_uk", "the Edinburgh Airport story", UK, [clicks(r"Edinburgh Airport")], False),
    ("uk: norfolk", "t_news_uk", "the Norfolk news", UK, [clicks(r"/england/norfolk$")], False),
    ("uk: scotland", "t_news_uk", "the Scotland news", UK, [clicks(r"/news/scotland$")], False),
    ("uk: fashion awards", "t_news_uk", "the Fashion Awards live page", UK, [clicks(r"Fashion Awards")], False),
    ("uk: olympics (not there)", "t_news_uk", "the story about the Olympics", UK, [ASK, SCROLL], True),
]
