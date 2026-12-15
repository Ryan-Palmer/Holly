"""His look at a page with a video on show (extension/page.js videoFrame, background.js withFrame):
Chrome's photograph of the tab came back black over a full-screen YouTube video, though the page
could read the frame (15 December). In headless Chrome; headless; skipped without Chrome."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

PAGE = """<!doctype html><body style="margin:0;background:#fff">
<canvas id=c width=320 height=180></canvas>
<video id=v muted autoplay style="position:fixed;left:0;top:0;width:640px;height:480px;background:#000"></video>
<script>
const g = document.getElementById('c').getContext('2d');
setInterval(() => { g.fillStyle = '#e04020'; g.fillRect(0, 0, 320, 180); }, 30);
document.getElementById('v').srcObject = document.getElementById('c').captureStream(30);
</script></body>"""


@pytest.fixture(scope="module")
def page():
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    pw = sync_playwright().start()
    try:
        browser = pw.chromium.launch(channel="chrome", headless=True)  # the installed Chrome, as Holly's own backend uses
    except Exception as e:
        pw.stop()
        pytest.skip(f"no headless Chrome: {e}")
    p = browser.new_page(viewport={"width": 800, "height": 600})
    yield p
    browser.close()
    pw.stop()


def test_the_page_reads_its_videos_frame_and_where_it_shows(page):
    page.set_content(PAGE)
    page.add_script_tag(path=str(ROOT / "extension" / "page.js"))
    page.wait_for_function("document.getElementById('v').videoWidth > 0")
    f = page.evaluate("holly.videoFrame()")
    assert f["jpeg"].startswith("data:image/jpeg")
    left, top, right, bottom = f["box"]  # 320x180 letterboxed in a 640x480 box: 640x360, centred
    assert (round(left), round(top), round(right), round(bottom)) == (0, 60, 640, 420)


def test_no_video_no_frame(page):
    page.set_content("<p>Just words.</p>")
    page.add_script_tag(path=str(ROOT / "extension" / "page.js"))
    assert page.evaluate("holly.videoFrame()") is None


def with_frame_source() -> str:
    js = (ROOT / "extension" / "background.js").read_text(encoding="utf-8")
    return js[js.index("// How bright a box"):js.index("// Run in the page's own world")]


SHOT = """async ([src, frameBright]) => {
  eval(src.replace('async function withFrame', 'globalThis.withFrame = async function')
          .replace('function brightness', 'globalThis.brightness = function'));
  const shot = new OffscreenCanvas(800, 600), g = shot.getContext('2d');
  g.fillStyle = '#fff'; g.fillRect(0, 0, 800, 600);
  g.fillStyle = '#000'; g.fillRect(0, 60, 640, 360);  // the video, black in the photograph
  const pic = new OffscreenCanvas(320, 180), p = pic.getContext('2d');
  p.fillStyle = frameBright ? '#e04020' : '#000'; p.fillRect(0, 0, 320, 180);
  const blob = await pic.convertToBlob({type: 'image/jpeg'});
  const jpeg = await new Promise(r => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(blob); });
  const marks = {boxes: [[300, 400, 340, 420, 7]], width: 800, height: 600};
  const noted = {};
  const out = await withFrame(shot.transferToImageBitmap(), 1, marks, {jpeg, box: [0, 60, 640, 420]}, noted);
  const at = new OffscreenCanvas(1, 1).getContext('2d');
  at.drawImage(out, 301, 410, 1, 1, 0, 0, 1, 1);  // inside the label, left of its number
  return {video: brightness(out, 100, 100, 200, 200), label: [...at.getImageData(0, 0, 1, 1).data].slice(0, 3),
          white: brightness(out, 700, 10, 50, 50), note: noted.note || ''};
}"""


def test_a_black_video_in_the_screenshot_gets_the_pages_frame_and_his_numbers(page):
    page.goto("about:blank")
    out = page.evaluate(SHOT, [with_frame_source(), True])
    assert out["video"] > 60  # the frame, not black
    r, g, b = out["label"]
    assert r > 200 and g > 180 and b < 80  # his number's yellow label, drawn again over it
    assert out["white"] > 240  # the rest of the page as photographed
    assert out["note"].startswith("the video was black in Chrome's photograph (0/255); the page's frame (")


def test_a_frame_black_in_the_page_too_leaves_the_screenshot_as_it_was(page):
    page.goto("about:blank")
    out = page.evaluate(SHOT, [with_frame_source(), False])
    assert out["video"] < 12 and out["note"].endswith(": left as it was")
