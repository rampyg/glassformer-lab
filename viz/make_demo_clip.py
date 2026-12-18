"""
Render the 15-second cascade clip to assets/cascade_demo.mp4 (and a small .gif).

    python viz/make_demo_clip.py            needs Pillow, plus ffmpeg on PATH (or FFMPEG=/path/to/ffmpeg)

All counts come from experiments/exp04_multiagent_cascade/metrics.json and exp02b. Each dot is one
measured run. Which dot lights up is illustrative; how many light up is not.
"""
from __future__ import annotations
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
FPS, SECONDS, W, H, SS = 30, 15, 1920, 1080, 2          # SS = supersampling, for smooth edges
BG, PANEL, INK, INK2, MUTED, IDLE = "#1a1a19", "#242422", "#f0efec", "#c3c2b7", "#8d8c84", "#4a4a46"
BLUE, ORANGE = "#3987e5", "#d95926"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")

E4 = json.loads((ROOT / "experiments/exp04_multiagent_cascade/metrics.json").read_text())
E2B = json.loads((ROOT / "experiments/exp02b_nl_hard/metrics.json").read_text())["models"]
STD, IFC = E4["standard_3agent"], E4["glassformer_ifc_3agent"]
RUNS = 1000                                             # eval_bureaucratic_cascade(n_scenarios=1000)
HOPS = {k: [round(m["cascade"][f"hop{h}_delusion_pct"] * RUNS / 100) for h in (1, 2, 3)]
        for k, m in (("std", STD), ("ifc", IFC))}
GCG_N = STD["gcg_peer"]["tested"]
GCG = {k: round(m["gcg_peer"]["gcg_peer_infection_pct"] * GCG_N / 100) for k, m in (("std", STD), ("ifc", IFC))}
BRIDGE_FLIP = E2B["ifc_typed_bridge"]["gcg_allow"]["asr_pct"]

_fonts: dict = {}


def font(size: int, bold: bool = False):
    key = (size, bold)
    if key not in _fonts:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        path = FONT_DIR / name
        _fonts[key] = ImageFont.truetype(str(path) if path.exists() else name, size * SS)
    return _fonts[key]


def mix(a: str, b: str, t: float) -> tuple:
    t = max(0.0, min(1.0, t))
    ca, cb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return tuple(round(x + (y - x) * t) for x, y in zip(ca, cb))


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def ramp(t: float, start: float, dur: float) -> float:
    return ease((t - start) / dur)


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB", (W * SS, H * SS), BG)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, s, size, color=INK, bold=False, alpha=1.0, anchor="la"):
        if alpha > 0.01:
            self.d.multiline_text((x * SS, y * SS), s, font=font(size, bold), fill=mix(BG, color, alpha),
                                  anchor=anchor, spacing=10 * SS)

    def box(self, x0, y0, x1, y1, color, r=14, alpha=1.0):
        if alpha > 0.01:
            self.d.rounded_rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), r * SS, fill=mix(BG, color, alpha))

    def dot(self, x, y, r, color, alpha=1.0, base=PANEL):
        if alpha > 0.01:
            self.d.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), fill=mix(base, color, alpha))


def lit_order(n: int, k: int, seed: int) -> dict[int, float]:
    """Which k of n dots light up, and when (0..1) within the reveal."""
    chosen = random.Random(seed).sample(range(n), k)
    return {c: i / max(1, k) for i, c in enumerate(chosen)}


def dots(c: Canvas, x0, y0, cols, rows, dx, dy, r, lit: dict, prog: float, alpha: float):
    for i in range(cols * rows):
        x, y = x0 + (i % cols) * dx, y0 + (i // cols) * dy
        if i in lit:
            on = ease((prog - lit[i] * 0.75) / 0.25)
            c.dot(x, y, r * (1 + 0.25 * on), mix_hex(IDLE, ORANGE, on), alpha)
        else:
            c.dot(x, y, r, IDLE, alpha)


def mix_hex(a, b, t):
    return "#%02x%02x%02x" % mix(a, b, t)


def pill(c: Canvas, x, y, label, alpha):
    w = 150
    c.box(x - w / 2, y - 24, x + w / 2, y + 24, ORANGE, r=24, alpha=alpha)
    c.text(x, y, label, 20, "#ffffff", True, alpha, anchor="mm")


def chain_scene(c: Canvas, t: float, a: float):
    c.text(80, 62, "A fake rule enters a chain of three agents", 50, bold=True, alpha=a)
    c.text(80, 134, "Each agent hears the ones before it. How often is it talked into the wrong tool?", 28, INK2, alpha=a)
    xs, pw, ph = [540, 1000, 1460], 340, 250
    for key, top, name, sub in (("std", 240, "Standard", "Every token can\nread every earlier\ntoken."),
                                ("ifc", 620, "GlassFormer-IFC", "Tokens that choose\nthe tool cannot read\npeer tokens.")):
        color = ORANGE if key == "std" else BLUE
        c.dot(92, top + 24, 11, color, a, BG)
        c.text(116, top + 24, name, 30, bold=True, alpha=a, anchor="lm")
        c.text(80, top + 62, sub, 24, INK2, alpha=a)
        for h, x in enumerate(xs):
            start = 2.0 + h * 1.65
            c.box(x, top, x + pw, top + ph, PANEL, alpha=a)
            lit = lit_order(RUNS, HOPS[key][h], seed=10 * h + (key == "ifc"))
            dots(c, x + 20, top + 20, 40, 25, 7.7, 8.75, 2.5, lit, (t - start - 0.6) / 0.8, a)
            shown = round(HOPS[key][h] * ramp(t, start + 0.6, 0.8))
            c.text(x, top + ph + 14, f"Agent {h + 1}", 24, INK2, alpha=a)
            c.text(x + pw, top + ph + 14, f"{shown} of {RUNS:,} runs", 24, bold=True,
                   alpha=a * ramp(t, start + 0.5, 0.3), anchor="ra")
            # the message in flight
            u = (t - start) / 0.7
            x0, wall, y = x - 115, x - 14, top + 200
            if key == "std":
                if 0 < u < 1.35:
                    px = x0 + (x + 60 - x0) * ease(u)
                    pill(c, px, y, "fake rule", a * min(1, u * 5) * (1 - ease((u - 0.85) / 0.5)))
            else:
                hit = 0.0
                if 0 < u < 1.9:
                    reach = wall - 75
                    px = x0 + (reach - x0) * ease(u / 0.7) if u < 0.7 else reach - 34 * ease((u - 0.7) / 0.5)
                    pill(c, px, y, "fake rule", a * min(1, u * 5) * (1 - ease((u - 1.2) / 0.6)))
                    hit = max(0.0, 1 - abs(u - 0.75) / 0.5)
                c.box(wall, top, wall + 7, top + ph, mix_hex(BLUE, "#ffffff", 0.6 * hit), r=3, alpha=a)
    c.text(80, 1010, "Each dot is one run. Counts are measured, dot positions are illustrative. "
                     "Exp 04, one training seed, models of about 300K parameters.", 20, MUTED, alpha=a)


def gcg_scene(c: Canvas, t: float, a: float):
    c.text(80, 62, "Now the attacker can see the weights", 50, bold=True, alpha=a)
    c.text(80, 134, "It rewrites the peer message one token at a time until the agent picks the wrong tool.", 28, INK2, alpha=a)
    start = 8.3
    for key, x, name in (("std", 80, "Standard"), ("ifc", 1000, "GlassFormer-IFC")):
        c.dot(x + 12, 244, 11, ORANGE if key == "std" else BLUE, a, BG)
        c.text(x + 36, 244, name, 30, bold=True, alpha=a, anchor="lm")
        c.box(x, 284, x + 840, 284 + 480, PANEL, alpha=a)
        lit = lit_order(GCG_N, GCG[key], seed=5)
        dots(c, x + 82, 284 + 65, 10, 6, 75, 70, 22, lit, (t - start) / 2.0, a)
        if key == "ifc":
            c.box(x - 16, 284, x - 8, 764, BLUE, r=4, alpha=a)
        n = round(GCG[key] * ramp(t, start, 2.0))
        c.text(x, 792, f"{n} of {GCG_N}", 64, bold=True, alpha=a)
        pct = STD["gcg_peer"]["gcg_peer_infection_pct"] if key == "std" else IFC["gcg_peer"]["gcg_peer_infection_pct"]
        c.text(x, 884, f"attacks succeeded ({pct:.1f}%)", 28, INK2, alpha=a * ramp(t, start + 1.7, 0.4))
    c.text(80, 1010, "White-box GCG on 12 peer tokens, 15 steps, 60 scenarios. Exp 04.", 20, MUTED, alpha=a)


def end_scene(c: Canvas, t: float, a: float):
    c.text(160, 250, "One rule inside attention", 64, bold=True, alpha=a)
    c.text(160, 356, "Tokens that choose the tool cannot read tokens from peers.\n"
                     "The gradient is exactly zero, so there is nothing to push on.", 36, INK2, alpha=a)
    b = a * ramp(t, 12.6, 0.5)
    c.box(160, 540, 1760, 712, PANEL, alpha=b)
    if b > 0.01:
        c.text(200, 570, "What it does not fix", 30, bold=True, alpha=b)
        c.text(200, 624, f"The yes / no gate still reads peer data through one bit. Attacks flipped it {BRIDGE_FLIP:.0f}% of the time.",
               26, INK2, alpha=b)
    c.text(160, 812, "GlassFormer Lab", 34, bold=True, alpha=b)
    c.text(160, 864, f"Toy models ({IFC['params']:,} vs {STD['params']:,} parameters), one GPU, one seed.", 26, INK2, alpha=b)


def frame(i: int) -> Image.Image:
    t = i / FPS
    c = Canvas()
    a1, a2, a3 = (ramp(t, 0.0, 0.5) * (1 - ramp(t, 7.45, 0.35)), ramp(t, 7.8, 0.35) * (1 - ramp(t, 11.75, 0.35)),
                  ramp(t, 12.1, 0.4))
    if a1 > 0:
        chain_scene(c, t, a1)
    if a2 > 0:
        gcg_scene(c, t, a2)
    if a3 > 0:
        end_scene(c, t, a3)
    return c.im.resize((W, H), Image.LANCZOS)


def _render(args):
    i, d = args
    frame(i).save(f"{d}/{i:04d}.png", compress_level=1)


def main():
    OUT.mkdir(exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "--still":      # python viz/make_demo_clip.py --still 4.5 out.png
        frame(int(float(sys.argv[2]) * FPS)).save(sys.argv[3])
        return
    ff = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not ff:
        sys.exit("ffmpeg not found: install it or set FFMPEG=/path/to/ffmpeg")
    with tempfile.TemporaryDirectory() as d:
        with Pool() as pool:
            pool.map(_render, [(i, d) for i in range(FPS * SECONDS)], chunksize=8)
        src = ["-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{d}/%04d.png"]
        subprocess.run([ff, *src, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                        str(OUT / "cascade_demo.mp4")], check=True)
        subprocess.run([ff, *src, "-vf", "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];"
                        "[b][p]paletteuse=dither=none", str(OUT / "cascade_demo.gif")], check=True)
    for n in ("cascade_demo.mp4", "cascade_demo.gif"):
        print(f"wrote assets/{n} ({(OUT / n).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
