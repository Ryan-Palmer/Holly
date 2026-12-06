"""Holly's face on screen, through OpenGL: the frame scaled to fit the window on black, or,
with `crt`, on an old monitor. One fragment shader draws it all, per pixel, on the GPU:

- the picture on curved glass, set in a plastic bezel, lit from above, its lip in shadow;
- scanlines drawn as an electron beam would, wider where the picture is bright (after
  Timothy Lottes' CRT shader, which he put in the public domain);
- a phosphor mask: red, green and blue stripes, a screen pixel each, as on an aperture grille;
- halation, a tight glow round bright parts, from the frame's mipmaps (the GPU's own
  shrunken copies, made as each frame arrives);
- a vignette, reflections (a soft sheen, the glass's rim catching the light), and a soft
  bar rolling down every few seconds, bending the picture as it passes;
- colour fringing: red and blue a little apart towards the sides, as a tube's three beams
  drift out of line at the edges;
- with `snow` (Christmas), light snow falling on the picture, three layers deep, behind the
  scanlines as if it were filmed;
- now and then, static, as if the ship had passed through a charged patch of space: snow
  that eases in, peaks and eases out over a few seconds, the lines tearing sideways and the
  colours parting further while it lasts (`Static`).

SDL's 2D renderer, used before, can't run a shader: its CRT look was layers blended over
the picture, and its glow, a blur, read as a halo.
"""

from __future__ import annotations

import numpy as np

ROLL_S = 4.0  # the rolling bar takes this long to drift down the screen (in 1.5 s, it raced)


class Hum:
    """The power light's brightness: never quite steady, as on a supply that sags and recovers.
    A few slow waves at odd rates, so it never repeats, and now and then a brief dip, about
    `every_s` apart, eased in and out. `level(now)` is a gain round 1, from about 0.87 to 1.1."""

    def __init__(self, every_s: float = 25.0, seed: int | None = None):
        import random

        self.rng = random.Random(seed)
        self.every_s = every_s
        self.phases = [self.rng.uniform(0, 6.283) for _ in range(3)]
        self.dip_at = self._gap()
        self.dip_depth = self.rng.uniform(0.06, 0.12)

    DIP_S = 0.35  # a dip's length, in and out

    def _gap(self) -> float:
        return self.every_s / 4 + self.rng.expovariate(1.333 / self.every_s)

    def level(self, now: float) -> float:
        import math

        waves = (0.5 * math.sin(6.283 * 0.31 * now + self.phases[0])
                 + 0.3 * math.sin(6.283 * 0.87 * now + self.phases[1])
                 + 0.2 * math.sin(6.283 * 2.3 * now + self.phases[2]))
        while now >= self.dip_at + self.DIP_S:  # that dip's over: the next
            self.dip_at += self.DIP_S + self._gap()
            self.dip_depth = self.rng.uniform(0.06, 0.12)
        x = (now - self.dip_at) / self.DIP_S
        dip = self.dip_depth * math.sin(math.pi * x) ** 2 if 0 <= x < 1 else 0.0
        return 1.0 + 0.06 * waves - dip


class Static:
    """When the screen crackles: bursts at random, `every_s` apart on average, each eased in
    over `rise_s`, held for `hold_s` and eased out over `fall_s`, at a strength between
    `peak` (lo, hi). `level(now)` is 0 between them."""

    def __init__(self, every_s: float = 60.0, rise_s: float = 0.8, hold_s: float = 0.5,
                 fall_s: float = 1.4, peak: tuple[float, float] = (0.35, 0.75), seed: int | None = None,
                 start: float = 0.0):
        import random

        self.rng = random.Random(seed)
        self.every_s, self.rise_s, self.hold_s, self.fall_s, self.peak = every_s, rise_s, hold_s, fall_s, peak
        self.length = rise_s + hold_s + fall_s
        self.at = start + self._gap()
        self.strength = self.rng.uniform(*peak)

    def _gap(self) -> float:  # never two close together: a third of the mean, at least
        return self.every_s / 3 + self.rng.expovariate(1.5 / self.every_s)

    def level(self, now: float) -> float:
        while now >= self.at + self.length:  # that one's over: the next
            self.at += self.length + self._gap()
            self.strength = self.rng.uniform(*self.peak)
        x = now - self.at
        if x < 0:
            return 0.0
        if x < self.rise_s:
            e = x / self.rise_s
        elif x < self.rise_s + self.hold_s:
            e = 1.0
        else:
            e = 1.0 - (x - self.rise_s - self.hold_s) / self.fall_s
        return self.strength * e * e * (3 - 2 * e)  # smoothstep: eased at both ends

VERTEX = """
#version 330
void main() {  // one triangle covering the window
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

FRAGMENT = """
#version 330
uniform sampler2D frame;
uniform vec2 res;        // the window, in pixels
uniform vec4 tv;         // the box the frame fits, x y w h, from the top left
uniform int crt;
uniform float bezel;     // the bezel's width, of the box's height
uniform float curve;     // how far the glass's corners are pulled in
uniform float corner;    // how round its corners are, of its half-height
uniform float lines;     // scanlines down the glass
uniform float mask;      // how strongly the phosphor stripes show
uniform float halation;  // the glow round bright parts
uniform float vignette;
uniform float lift;      // the glass's black, lifted
uniform float bar;       // the rolling bar, 0 to 1 on its way down, or -1
uniform float bend;      // how far it pushes the picture sideways, of the glass's width
uniform float fringe;   // red and blue apart at the sides, of the picture's width
uniform float static_level;  // the static now, 0 to 1
uniform float seconds;  // for the static's grain, which moves
uniform float frame_aspect;  // Ditto's frames, width over height: cropped to the glass's shape
uniform int has_case;    // a picture of the monitor's case, laid over it all
uniform sampler2D case_image;
uniform vec4 hole;       // its screen opening, x y w h, of the picture
uniform vec3 led;        // its power light: x, y of the picture, radius of its height (z 0: none)
uniform float led_gain;  // the light's brightness now (Hum)
uniform int snow;        // Christmas: snow falling on the picture
uniform float snow_time; // its seconds, for the flakes' fall
out vec4 color;

float box_dist(vec2 p, vec2 half_size, float r) {  // < 0 inside a rounded box, in its units
    vec2 q = abs(p) - half_size + r;
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

vec3 at(vec2 uv, float lod) { return textureLod(frame, uv, lod).rgb; }

vec3 split(vec2 uv, float lod, float dx) {  // red and blue `dx` apart, either side of green
    return vec3(textureLod(frame, uv + vec2(dx, 0.0), lod).r, textureLod(frame, uv, lod).g,
                textureLod(frame, uv - vec2(dx, 0.0), lod).b);
}

float hash(vec2 v) { return fract(sin(dot(v, vec2(12.9898, 78.233))) * 43758.5453); }

float flakes(vec2 q, float t) {  // light snow at q (the picture, 0 to 1 down, its width over its height across)
    float lit = 0.0;
    for (int i = 0; i < 3; i++) {  // far to near: smaller, slower, fainter, then larger and faster
        float fi = float(i);
        float cells = 16.0 - fi * 4.0;                 // across the height
        float fall = 0.035 + fi * 0.025;               // of the height a second
        vec2 g = q * cells;
        g.y -= t * fall * cells;
        g.x += sin(t * 0.4 + g.y * 0.6 + fi * 2.1) * 0.35;  // drifting from side to side
        vec2 cell = floor(g), f = fract(g);
        float k = hash(cell + fi * 31.7);
        if (k > 0.30) continue;                        // most cells empty: light snow
        vec2 c = vec2(hash(cell + 3.1 + fi), hash(cell + 7.7 + fi)) * 0.6 + 0.2;
        c.x += 0.12 * sin(t * (0.9 + k * 2.0) + k * 40.0);  // each flake's own flutter
        float r = (0.035 + 0.03 * fi) * (0.7 + k);
        float d = length(f - c);
        lit += smoothstep(r, r * 0.25, d) * (0.45 + 0.25 * fi);
    }
    return min(lit, 1.0);
}

vec3 beam(float dist, vec3 c) {  // a scanline's light at `dist` lines from its centre
    vec3 width = 0.30 + 0.32 * sqrt(c);  // brighter, wider
    return exp(-dist * dist / (width * width) * 1.3);
}

void main() {
    vec2 p = vec2(gl_FragCoord.x, res.y - gl_FragCoord.y);
    if (crt == 0) {
        vec2 uv = (p - tv.xy) / tv.zw;
        bool inside = all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
        vec3 col = inside ? at(uv, 0.0) : vec3(0.0);
        if (snow == 1 && inside) col = mix(col, vec3(0.95, 0.97, 1.0), flakes(uv * vec2(tv.z / tv.w, 1.0), snow_time));
        color = vec4(col, 1.0);
        return;
    }
    float m = bezel * tv.w;
    vec4 glass = has_case == 1 ? vec4(tv.xy + hole.xy * tv.zw, hole.zw * tv.zw) : vec4(tv.xy + m, tv.zw - 2.0 * m);
    vec2 half_glass = glass.zw * 0.5;
    vec2 c = (p - glass.xy - half_glass) / half_glass;              // -1 to 1 across the glass
    vec2 s = vec2(c.x / (1.0 - curve * c.y * c.y), c.y / (1.0 - curve * c.x * c.x));  // the picture there
    float dg = box_dist(s * half_glass, half_glass, min(half_glass.x, half_glass.y) * corner);  // px from the glass's edge
    float band = 0.4;                                                // the bar's height, in the same units
    float bar_y = -1.0 - band * 0.5 + bar * (2.0 + band);            // its centre
    if (bar >= 0.0) {  // the picture, not the glass
        float d = (s.y - bar_y) / (band * 0.5);
        if (abs(d) < 1.0) s.x -= sin(d * 3.14159) * (1.0 - d * d) * bend * 2.0;
    }
    float r2 = clamp((c.x * c.x * 0.9 + c.y * c.y) / 1.9, 0.0, 1.0);
    float lit = pow(clamp(0.5 - 0.35 * c.x - 0.65 * c.y, 0.0, 1.0), 1.5);  // light from above, to the left
    vec2 uv = clamp(s * 0.5 + 0.5, 0.0, 1.0);
    // The middle of the frame, cut to the glass's shape: 4:3 from Ditto's 16:9.
    float cut = (glass.z / glass.w) / frame_aspect;
    vec2 fuv = cut < 1.0 ? vec2(0.5 + (uv.x - 0.5) * cut, uv.y) : vec2(uv.x, 0.5 + (uv.y - 0.5) / cut);

    // The glass. At least three screen pixels a scanline: closer, they beat against the
    // pixel grid in bands and rings (360 lines on a 380-pixel screen did).
    float n = max(min(lines, floor(glass.w / 3.0)), 60.0);
    float y = uv.y * n - 0.5;
    float f = fract(y);
    float x_lod = 1.2;  // a little horizontal softness, as a beam has
    float tick = floor(seconds * 30.0);  // the static's grain changes 30 times a second
    // Static tears the lines sideways, each its own way, now and then a band together.
    float tear = (hash(vec2(floor(y), tick)) - 0.5) * 0.004 + (hash(vec2(floor(y / 24.0), tick)) - 0.5) * 0.012;
    float sx = fuv.x + tear * static_level;
    float dx = (fringe * c.x + fringe * 0.6 * sign(c.x) * static_level) * (cut < 1.0 ? cut : 1.0);
    vec2 ya = vec2(sx, (floor(y) + 0.5) / n), yb = vec2(sx, (floor(y) + 1.5) / n);
    if (cut >= 1.0) { ya.y = 0.5 + (ya.y - 0.5) / cut; yb.y = 0.5 + (yb.y - 0.5) / cut; }
    vec3 a = mix(split(ya, 0.0, dx), split(ya, x_lod, dx), 0.5);
    vec3 b = mix(split(yb, 0.0, dx), split(yb, x_lod, dx), 0.5);
    vec3 pic = a * beam(f, a) + b * beam(1.0 - f, b);
    pic *= 1.25;  // the beam's gaps darken it: brought back up
    pic += (at(fuv, 4.0) * 0.7 + at(fuv, 6.0) * 0.3) * halation;
    if (static_level > 0.0) {  // snow: grains two pixels wide, on the scanlines, the picture dimmed under it
        float snow = hash(vec2(floor(p.x / 2.0), floor(y)) + tick * 0.37);
        snow = pow(snow, 3.0) * (0.6 + 0.4 * beam(f, vec3(snow)).r);
        float flick = 1.0 - 0.25 * static_level * hash(vec2(tick, 7.0));
        pic = pic * (1.0 - 0.55 * static_level) * flick + vec3(0.95, 1.0, 1.0) * snow * static_level * 1.1;
    }
    if (snow == 1) {  // on the picture: under the scanlines, the mask and the glass
        float sn = flakes(uv * vec2(glass.z / glass.w, 1.0), snow_time);
        pic = mix(pic, vec3(0.95, 0.97, 1.0) * (0.75 + 0.35 * beam(f, vec3(sn)).r), sn);
    }
    int k = int(mod(gl_FragCoord.x, 3.0));
    // Phosphors are tiny beside a screen: on a small window, a pixel each, they read as a
    // grid over him, so they fade there.
    float mk = mask * clamp((glass.w - 300.0) / 700.0, 0.25, 1.0);
    vec3 stripes = vec3(1.0 - mk);
    stripes[k] = 1.0 + mk * 0.6;
    pic *= stripes;
    pic *= 1.0 - vignette * pow(r2, 1.6);
    pic += vec3(0.9, 1.0, 1.0) * lift * (1.0 - 0.6 * r2);
    if (bar >= 0.0) {
        float d = (c.y - bar_y) / (band * 0.5);
        if (abs(d) < 1.0) pic += 0.07 * (cos(d * 3.14159) + 1.0) * 0.5;
    }
    vec2 h = c + vec2(0.55, 0.6);
    pic += exp(-(h.x * h.x * 2.2 + h.y * h.y * 5.5)) * 0.10;               // a soft sheen
    pic += exp(dg / (tv.w * 0.010)) * lit * 0.45;                          // the rim catching the light

    // The case.
    vec2 rel = (p - tv.xy) / tv.zw;
    if (has_case == 1) {  // a picture of it, over the glass, its plastic lit a little by the glow
        bool inside = all(greaterThanEqual(rel, vec2(0.0))) && all(lessThanEqual(rel, vec2(1.0)));
        vec4 plastic = texture(case_image, rel);
        vec3 tube = mix(pic, vec3(0.015), smoothstep(-1.0, 1.0, dg));  // past the glass: the tube's dark rim
        vec3 lit_case = plastic.rgb + at(fuv, 6.0) * halation * 0.6 * exp(-max(dg, 0.0) / (tv.w * 0.012));
        if (led.z > 0.0) {  // the power light and its glow, a touch brighter or dimmer as the supply wavers
            float r = led.z * tv.w;
            float m = 1.0 - smoothstep(r * 0.6, r * 3.0, length((rel - led.xy) * tv.zw));
            lit_case *= mix(1.0, led_gain, m);
        }
        color = vec4(inside ? mix(tube, lit_case, plastic.a) : vec3(0.0), 1.0);
        return;
    }
    float tone = (30.0 + 14.0 * (1.0 - rel.y)) / 255.0;                   // lighter at the top
    tone *= 1.0 - 0.75 * exp(-max(dg, 0.0) / (tv.w * 0.02));              // its lip in shadow
    tone += exp(-pow((dg - tv.w * 0.004) / (tv.w * 0.003), 2.0)) * (0.4 + 0.6 * lit) * 40.0 / 255.0;  // the lip's edge
    float dc = box_dist(p - tv.xy - tv.zw * 0.5, tv.zw * 0.5, tv.w * 0.09);
    tone += exp(-pow((dc + tv.w * 0.006) / (tv.w * 0.005), 2.0)) * clamp(1.0 - rel.y * 1.6, 0.0, 1.0) * 16.0 / 255.0;
    vec3 case_col = vec3(0.97, 0.98, 1.02) * tone;
    case_col += at(fuv, 6.0) * halation * 0.8 * exp(-max(dg, 0.0) / (tv.w * 0.008));  // the glow, spilling onto it

    vec3 col = mix(pic, case_col, smoothstep(-1.0, 1.0, dg));
    col *= 1.0 - smoothstep(-1.0, 1.0, dc);                                // black past the case
    color = vec4(col, 1.0);
}
"""


class Screen:
    """The face window's picture. `frame_size`: Ditto's frames, (w, h)."""

    def __init__(self, ctx, frame_size: tuple[int, int], crt: bool = False, case: np.ndarray | None = None,
                 aspect: float = 4 / 3, curve: float = 0.07, lines: float = 360, mask: float = 0.22,
                 halation: float = 0.12, vignette: float = 0.5, lift: float = 0.045, bezel: float = 0.065,
                 every_s: float = 12.0, bend: float = 0.006, fringe: float = 0.0012,
                 static: Static | None = None, snow: bool = False):
        """With `crt`: `case`, a picture of the monitor (h, w, 4 RGBA), its screen opening
        transparent, laid over the glass; without one, a plain bezel, the set `aspect` wide
        (4:3: the middle of Ditto's 16:9)."""
        import moderngl

        self.ctx, self.frame_size, self.crt, self.every_s, self.snow = ctx, frame_size, crt, every_s, snow
        self.lines, self.bezel, self.hole = lines, bezel, None
        self.static = static if static is not None else Static()
        self.hum, self.led = Hum(), None
        self.aspect = aspect
        self.program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.vao = ctx.vertex_array(self.program, [])
        self.texture = ctx.texture(frame_size, 3)
        self.texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.texture.repeat_x = self.texture.repeat_y = False
        self.texture.build_mipmaps()
        settings = dict(crt=int(crt), curve=curve, lines=lines, mask=mask, halation=halation,
                        vignette=vignette, lift=lift, bezel=bezel, bend=bend, fringe=fringe,
                        frame_aspect=frame_size[0] / frame_size[1], has_case=int(case is not None), corner=0.16,
                        snow=int(snow))
        if case is not None:
            # The case's opening gives the glass its shape: drawn a little flatter and squarer
            # than any monitor's, the glass fills it, and the plastic covers what's spare.
            settings.update(curve=min(curve, 0.025), corner=0.04)
            rgba, hole = opening(case)
            self.case = ctx.texture((rgba.shape[1], rgba.shape[0]), 4, np.ascontiguousarray(rgba))
            self.case.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            self.case.build_mipmaps()
            self.program["case_image"].value = 1
            settings["hole"] = self.hole = hole
            self.aspect = rgba.shape[1] / rgba.shape[0]
            if (spot := led_spot(case)) is not None:
                settings["led"] = self.led = spot
        for name, value in settings.items():
            self.program[name].value = value

    def update(self, img: np.ndarray):
        """A new frame: (h, w, 3) RGB bytes, top row first."""
        self.texture.write(np.ascontiguousarray(img, dtype=np.uint8))
        if self.crt:
            self.texture.build_mipmaps()  # for the glow and the beam's softness

    def rolling(self, now: float) -> bool:
        """Is the bar on its way down, static on the screen, or snow falling? Then it's worth drawing
        smoothly, frame or no frame."""
        return self.snow or (self.crt and (now % self.every_s < ROLL_S or self.static.level(now) > 0))

    def scanline_rows(self, size: tuple[int, int]) -> float:
        """How many of the frame's rows one scanline spans, in a window `size` (w, h): as the shader
        has it, the glass's height over three, at most `lines`. 0 without the CRT look."""
        if not self.crt:
            return 0.0
        w, h = size
        dh = w / self.aspect if w / h < self.aspect else h
        glass = self.hole[3] * dh if self.hole else dh * (1 - 2 * self.bezel)
        return self.frame_size[1] / max(min(self.lines, glass // 3), 60)

    def draw(self, size: tuple[int, int], now: float):
        """Draw the frame into a window `size` (w, h), as large as fits, centred."""
        w, h = size
        fw, fh = self.frame_size
        aspect = self.aspect if self.crt else fw / fh  # the set (4:3, or the case's), or just the frame
        dw, dh = (w, w / aspect) if w / h < aspect else (h * aspect, h)
        self.ctx.viewport = (0, 0, w, h)
        self.program["res"].value = (w, h)
        self.program["tv"].value = ((w - dw) / 2, (h - dh) / 2, dw, dh)
        phase = (now % self.every_s) / ROLL_S
        self.program["bar"].value = phase if self.crt and phase < 1 else -1.0
        if self.crt:
            self.program["static_level"].value = self.static.level(now)
            if self.led is not None:
                self.program["led_gain"].value = self.hum.level(now)
            self.program["seconds"].value = now % 1000.0  # small, for the shader's float hash
        if self.snow:
            self.program["snow_time"].value = now % 3600.0  # small, for the shader's float hash
        self.texture.use(0)
        if self.crt and hasattr(self, "case"):
            self.case.use(1)
        self.vao.render(vertices=3)


def led_spot(case: np.ndarray) -> tuple[float, float, float] | None:
    """A monitor picture's power light, if it has one: the patch of bright green, as x, y of the
    picture and its radius of the picture's height. None without one."""
    rgb = case[..., :3].astype(np.int16)
    green = (rgb[..., 1] > 170) & (rgb[..., 1] > rgb[..., 0] + 60) & (rgb[..., 1] > rgb[..., 2] + 50)
    if case.shape[2] == 4:
        green &= case[..., 3] > 200
    n = int(green.sum())
    if n < 12:
        return None
    ys, xs = np.nonzero(green)
    h, w = case.shape[:2]
    return float(xs.mean() / w), float(ys.mean() / h), float(np.sqrt(n / np.pi) / h)


def opening(case: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """A monitor's picture (h, w, 4 RGBA): its screen opening, the see-through part its
    frame surrounds, as x, y, w, h of the picture; and the picture with the see-through
    space round the case made black, so only the opening shows the glass."""
    import cv2

    h, w = case.shape[:2]
    clear = (case[..., 3] < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clear, connectivity=4)
    edge = set(labels[0]) | set(labels[-1]) | set(labels[:, 0]) | set(labels[:, -1])
    inner = [i for i in range(1, n) if i not in edge]
    if not inner:
        raise ValueError("the monitor's picture has no see-through screen opening")
    hole = max(inner, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    x, y, bw, bh = (stats[hole, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    out = case.copy()
    outside = np.isin(labels, list(edge - {0})) & (clear == 1)
    out[outside] = (0, 0, 0, 255)
    return out, (x / w, y / h, bw / w, bh / h)
