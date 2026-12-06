"""Christmas mode (6 December): `--christmas` puts a hat on his face (face/make_hat.py, drawn onto
the still Ditto animates) and snow on his screen (face/screen.py's shader)."""

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

from app import face_player
from app.config import FaceConfig

ROOT = Path(__file__).resolve().parents[1]


def hat_module():
    spec = importlib.util.spec_from_file_location("make_hat", ROOT / "face" / "make_hat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_face_server_is_told(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(face_player.subprocess, "Popen", lambda cmd, **kw: seen.append(cmd))
    monkeypatch.setattr(face_player, "ROOT", tmp_path)
    face_player.start_server(FaceConfig(christmas=True), "Windows WASAPI", "")
    face_player.start_server(FaceConfig(), "Windows WASAPI", "")
    assert "--christmas" in seen[0] and "--christmas" not in seen[1]


def test_the_hat_sits_on_his_head_and_leaves_the_rest_alone(tmp_path):
    grey = np.full((1024, 1820, 3), 90, np.uint8)  # his still's size; a flat grey for him
    Image.fromarray(grey).save(tmp_path / "still.png")
    hat_module().make(tmp_path / "still.png", tmp_path / "hat.png", scale=1)
    out = np.asarray(Image.open(tmp_path / "hat.png").convert("RGB")).astype(int)
    r, g, b = out[100, 900]  # the velvet, above his crown
    assert r > 2 * g and r > 2 * b
    assert out[290, 885].min() > 150  # the fur band, across his hairline: white
    pom = out[420:460, 1260:1300].reshape(-1, 3).mean(0)  # the pompom, hanging by his head
    assert pom.min() > 150
    assert np.abs(out[600:, :] - 90).max() <= 3  # his face and below: untouched
    assert np.abs(out[:, :500] - 90).max() <= 3


def test_a_cut_out_hat_lands_with_its_brim_where_its_aimed(tmp_path):
    mod = hat_module()
    Image.fromarray(np.full((1024, 1820, 3), 20, np.uint8)).save(tmp_path / "still.png")  # his near-black
    hat = np.zeros((100, 200, 4), np.uint8)
    hat[..., 0], hat[..., 3] = 220, 255  # a red block, its brim along its bottom
    Image.fromarray(hat).save(tmp_path / "hat.png")
    (tmp_path / "hat.json").write_text('{"brim": [0, 100, 200, 100]}')
    mod.place(tmp_path / "still.png", tmp_path / "out.png", tmp_path / "hat.png",
              brim_on_him=((600, 400), (1200, 400)), shrink=1.0, flip=False)
    out = np.asarray(Image.open(tmp_path / "out.png").convert("RGB")).astype(int)
    assert out[300, 900, 0] > 180 and out[300, 900, 1] < 60  # the hat: 3x, above its brim
    assert np.abs(out[450, 900] - 20).max() <= 12  # below the brim: him, in its shadow at most
    assert np.abs(out[900, 100] - 20).max() <= 1  # far off: untouched


def test_his_still_made_smaller_leaves_no_box_round_it(tmp_path):
    mod = hat_module()
    Image.fromarray(np.full((1024, 1820, 3), 14, np.uint8)).save(tmp_path / "still.png")
    hat = np.zeros((10, 10, 4), np.uint8)
    Image.fromarray(hat).save(tmp_path / "hat.png")
    (tmp_path / "hat.json").write_text('{"brim": [0, 10, 10, 10]}')
    mod.place(tmp_path / "still.png", tmp_path / "out.png", tmp_path / "hat.png", shrink=0.85)
    out = np.asarray(Image.open(tmp_path / "out.png").convert("RGB")).astype(int)
    assert np.abs(out - 14).max() <= 2  # all his near-black: the border filled to match


def test_without_a_cut_out_hat_the_drawn_one(tmp_path, monkeypatch):
    mod = hat_module()
    monkeypatch.setattr(mod, "HAT", tmp_path / "none.png")
    called = []
    monkeypatch.setattr(mod, "make", lambda image, out: called.append(out) or out)
    mod.christmas(tmp_path / "still.png", tmp_path / "out.jpg")
    assert called == [tmp_path / "out.jpg"]


def started_with(monkeypatch, module, cls_name, argv):
    """What `module`'s main() would start Holly with, from the command line `argv`."""
    import sys

    seen = {}

    class Fake:
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)

        async def run(self):
            return None

    monkeypatch.setattr(module, cls_name, Fake)
    monkeypatch.setattr(sys, "argv", ["holly", *argv])
    module.main()
    return seen


def test_both_ways_of_starting_him_take_christmas(monkeypatch):
    # app.listen had its own list of options and rejected --christmas: he wouldn't start (6 December).
    from app import listen, speak

    assert started_with(monkeypatch, speak, "Holly", ["--christmas"])["christmas"] is True
    got = started_with(monkeypatch, listen, "ListeningHolly", ["--christmas", "--no-wake"])
    assert got["christmas"] is True and got["wake"] is False
    assert started_with(monkeypatch, listen, "ListeningHolly", [])["christmas"] is None  # holly.toml's
