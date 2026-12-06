"""SVG helpers for Vector Forge: parsing, colors, palette clustering, geometry, text, animation.

Everything here works on SVG text or ElementTree objects. Nothing touches the GPU or the model.
"""
import colorsys
import io
import re
from collections import Counter
from copy import deepcopy
from xml.etree import ElementTree as ET

import cairosvg
import matplotlib.colors as mcolors
import numpy as np
from PIL import Image

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

COLOR_PROPS = ("fill", "stroke", "stop-color", "flood-color", "lighting-color")
DRAWABLE = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon"}
NON_VISUAL = {"defs", "style", "title", "desc", "metadata", "marker", "clipPath", "mask",
              "linearGradient", "radialGradient", "pattern", "symbol"}
_RGB_FN = re.compile(r"rgba?\(\s*([\d.]+%?)\s*[, ]\s*([\d.]+%?)\s*[, ]\s*([\d.]+%?)")


def local(tag: str) -> str:
    """Strip the XML namespace from an element tag."""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def parse_svg(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def to_svg(root: ET.Element) -> str:
    return ET.tostring(root, encoding="unicode")


def extract_svg(raw: str) -> str:
    """Return the first complete <svg>…</svg> block, validated as XML."""
    match = re.search(r"<svg\b.*?</svg>", raw, re.S)
    if not match:
        raise RuntimeError(
            "The model output contains no complete <svg> block. It may have hit the token "
            "limit or looped. For photos, add higher temperatures (0.6–0.8) to SAMPLING."
        )
    svg = match.group(0)
    ET.fromstring(svg)  # raises ParseError on malformed XML
    return svg


# ── Colors ─────────────────────────────────────────────────────────────────
def parse_color(value: str | None) -> str | None:
    """Normalize a CSS color to '#rrggbb'; return None for none/url()/unknown."""
    if not value:
        return None
    v = value.strip().lower()
    if v in {"none", "transparent", "currentcolor", "inherit"} or v.startswith("url("):
        return None
    m = _RGB_FN.match(v)
    if m:
        comps = [float(c[:-1]) * 2.55 if c.endswith("%") else float(c) for c in m.groups()]
        return "#%02x%02x%02x" % tuple(int(round(min(255, max(0, c)))) for c in comps)
    try:
        return mcolors.to_hex(v)
    except ValueError:
        return None


def hex_to_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)


def rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(round(min(255, max(0, c)))) for c in rgb)


def _style_items(style: str) -> list[tuple[str, str]]:
    items = []
    for part in style.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            items.append((k.strip(), v.strip()))
    return items


def map_colors(root: ET.Element, fn) -> None:
    """Replace every color in attributes and inline styles with fn('#rrggbb')."""
    for el in root.iter():
        for prop in COLOR_PROPS:
            hx = parse_color(el.get(prop))
            if hx:
                el.set(prop, fn(hx))
        style = el.get("style")
        if style:
            items = []
            for k, v in _style_items(style):
                hx = parse_color(v) if k in COLOR_PROPS else None
                items.append((k, fn(hx) if hx else v))
            el.set("style", ";".join(f"{k}:{v}" for k, v in items))


def color_counts(root: ET.Element) -> Counter:
    counts = Counter()
    map_colors(deepcopy(root), lambda hx: counts.update([hx]) or hx)
    return counts


def cluster_palette(counts: Counter, k: int) -> tuple[list[str], dict[str, int]]:
    """Weighted k-means in RGB. Returns representative colors and a color→cluster map.

    Each cluster is represented by its most frequent real color, so the picker always starts
    from a color that is present in the drawing.
    """
    hexes = list(counts)
    if not hexes:
        return [], {}
    X = np.stack([hex_to_rgb(h) for h in hexes])
    w = np.array([counts[h] for h in hexes], dtype=float)
    k = max(1, min(k, len(hexes)))
    idx = [int(np.argmax(w))]                       # farthest-point initialization
    for _ in range(1, k):
        d = np.min(((X[:, None, :] - X[idx][None]) ** 2).sum(-1), axis=1)
        idx.append(int(np.argmax(d)))
    C = X[idx].copy()
    for _ in range(30):
        labels = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        new_C = np.stack([
            np.average(X[labels == j], axis=0, weights=w[labels == j]) if np.any(labels == j) else C[j]
            for j in range(k)
        ])
        if np.allclose(new_C, C):
            break
        C = new_C
    order = sorted(range(k), key=lambda j: -w[labels == j].sum())
    remap = {old: new for new, old in enumerate(order)}
    mapping = {h: remap[int(labels[i])] for i, h in enumerate(hexes)}
    reps = []
    for j in order:
        members = [i for i in range(len(hexes)) if labels[i] == j]
        reps.append(hexes[max(members, key=lambda i: w[i])] if members else rgb_to_hex(C[j]))
    return reps, mapping


# ── Palette presets: functions from a representative color to a target color ─
def _hls(hx):
    r, g, b = hex_to_rgb(hx) / 255
    return colorsys.rgb_to_hls(r, g, b)


def _from_hls(h, l, s):
    return rgb_to_hex(np.array(colorsys.hls_to_rgb(h, min(1, max(0, l)), min(1, max(0, s)))) * 255)


def _luma(hx):
    r, g, b = hex_to_rgb(hx) / 255
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _mix(a, b, t):
    return rgb_to_hex(hex_to_rgb(a) * (1 - t) + hex_to_rgb(b) * t)


PRESETS = {
    "Original": lambda hx: hx,
    "Monochrome": lambda hx: rgb_to_hex([_luma(hx) * 255] * 3),
    "Inverted": lambda hx: _from_hls(_hls(hx)[0], 1 - _hls(hx)[1] * 0.92, _hls(hx)[2]),
    "Duotone": lambda hx: _mix("#2d1e4f", "#ffd6a5", _luma(hx)),
    "Neon": lambda hx: (
        "#0d0221" if _hls(hx)[1] > 0.82
        else "#e0fbfc" if _hls(hx)[2] < 0.15 and _hls(hx)[1] < 0.3
        else _from_hls(_hls(hx)[0], 0.58, 1.0)
    ),
    "Blueprint": lambda hx: "#1d3f73" if _luma(hx) > 0.82 else _mix("#e8f1ff", "#8fb3e8", _luma(hx)),
}


# ── Geometry ───────────────────────────────────────────────────────────────
def viewbox(root: ET.Element) -> tuple[float, float, float, float]:
    vb = root.get("viewBox")
    if vb:
        x, y, w, h = (float(v) for v in re.split(r"[\s,]+", vb.strip()))
        return x, y, w, h
    num = lambda v: float(re.sub(r"[^\d.]", "", v or "0") or 0)
    return 0.0, 0.0, num(root.get("width")) or 1024.0, num(root.get("height")) or 1024.0


def fit_to_source(svg: str, src_w: int, src_h: int) -> str:
    """Crop the square canvas the model draws on back to the source aspect ratio.

    The input was padded to a square. The model leaves the padding transparent, so cutting the
    viewBox back to the content box gives an SVG whose frame matches the source pixel for pixel.
    """
    root = parse_svg(svg)
    x, y, w, h = viewbox(root)
    scale = min(w / src_w, h / src_h)
    cw, ch = src_w * scale, src_h * scale
    cx, cy = x + (w - cw) / 2, y + (h - ch) / 2
    root.set("viewBox", f"{cx:g} {cy:g} {cw:g} {ch:g}")
    root.set("width", f"{round(cw)}")
    root.set("height", f"{round(ch)}")
    return to_svg(root)


def zoom_svg(svg: str, zoom: float, cx: float, cy: float, out_w: int) -> tuple[str, tuple]:
    """Return a cropped SVG and the normalized crop box (left, top, right, bottom)."""
    root = parse_svg(svg)
    x, y, w, h = viewbox(root)
    nw, nh = w / zoom, h / zoom
    nx = min(max(x + cx * w - nw / 2, x), x + w - nw)
    ny = min(max(y + cy * h - nh / 2, y), y + h - nh)
    root.set("viewBox", f"{nx:g} {ny:g} {nw:g} {nh:g}")
    root.set("width", str(out_w))
    root.set("height", str(round(out_w * nh / nw)))
    box = ((nx - x) / w, (ny - y) / h, (nx - x + nw) / w, (ny - y + nh) / h)
    return to_svg(root), box


def rasterize(svg: str, width: int, background: str | None = None) -> Image.Image:
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=width, background_color=background)
    return Image.open(io.BytesIO(png)).convert("RGBA")


def match_score(svg: str, source: Image.Image, width: int = 512) -> float:
    """How far an SVG is from its source image; lower is better, 0 is identical.

    Both images are compared at `width` pixels on white. The score adds the mean color
    difference to the mean difference of their edge maps, so a missing thin line (a maze wall,
    an eye marking) costs as much as a wrong fill color, even though it covers few pixels.
    """
    height = max(1, round(width * source.height / source.width))
    flat = source.convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", flat.size, "white"), flat).convert("RGB")
    a = np.asarray(flat.resize((width, height), Image.Resampling.LANCZOS), np.float32)
    b = np.asarray(rasterize(svg, width, "white").convert("RGB")
                   .resize((width, height), Image.Resampling.LANCZOS), np.float32)

    def edges(img):
        gray = img.mean(axis=2)
        return np.abs(np.diff(gray, axis=0))[:, :-1] + np.abs(np.diff(gray, axis=1))[:-1, :]

    return float(np.abs(a - b).mean() + np.abs(edges(a) - edges(b)).mean())


# ── Text ───────────────────────────────────────────────────────────────────
def element_text(el: ET.Element) -> str:
    return "".join(el.itertext()).strip()


def text_lines(el: ET.Element) -> list[str]:
    """Lines of a <text> element: one per <tspan>, or a single line."""
    tspans = [c for c in el if local(c.tag) == "tspan"]
    parts = ["".join(t.itertext()) for t in tspans] if tspans else [element_text(el)]
    return [" ".join(p.split()) for p in parts]


def set_text_lines(el: ET.Element, lines: list[str]) -> None:
    """Rewrite a <text> element line by line, keeping each <tspan>'s position and style."""
    tspans = [c for c in el if local(c.tag) == "tspan"]
    for node in [el, *tspans]:
        for attr in ("textLength", "lengthAdjust"):   # stretched text would distort after edits
            node.attrib.pop(attr, None)
    if tspans:
        for i, t in enumerate(tspans):
            for child in list(t):
                t.remove(child)
            last = i == len(tspans) - 1
            t.text = " ".join(lines[i:]) if last else (lines[i] if i < len(lines) else "")
    else:
        for child in list(el):
            el.remove(child)
        el.text = " ".join(lines)
    if el.get("data-ocr") is not None:
        el.set("data-ocr", " ".join(lines))


# ── Animation ──────────────────────────────────────────────────────────────
def add_draw_on(svg: str, duration: float = 1.2, stagger: float = 0.08, fill_fade: float = 0.6) -> str:
    """Make each shape trace its outline, then fade in its fill.

    `pathLength="1"` normalizes every outline to a length of 1, so a single
    stroke-dasharray/dashoffset animation works for every shape. Shapes without a stroke get a
    temporary outline in their own fill color, which fades out once the fill appears.
    """
    root = parse_svg(svg)
    _, _, vw, _ = viewbox(root)
    parents = {c: p for p in root.iter() for c in p}

    def inherited(el, prop, default):
        while el is not None:
            v = el.get(prop)
            for k, sv in _style_items(el.get("style", "")):
                if k == prop:
                    v = sv
            if v is not None:
                return v
            el = parents.get(el)
        return default

    def hidden_in_defs(el):
        p = parents.get(el)
        while p is not None:
            if local(p.tag) in NON_VISUAL:
                return True
            p = parents.get(p)
        return False

    order = 0
    for el in root.iter():
        tag = local(el.tag)
        if hidden_in_defs(el):
            continue
        delay = order * stagger
        if tag in DRAWABLE:
            stroke = inherited(el, "stroke", "none")
            if parse_color(stroke) is None:
                fill = parse_color(inherited(el, "fill", "#000000")) or "#333333"
                el.set("stroke", fill)
                el.set("stroke-width", f"{vw / 260:g}")
                fill_anim = "fg-fill-ghost"
            else:
                fill_anim = "fg-fill"
            el.set("pathLength", "1")
            anim = (f"animation:fg-draw {duration:g}s ease-in-out {delay:.3f}s forwards,"
                    f"{fill_anim} {fill_fade:g}s ease {delay + duration * 0.85:.3f}s forwards")
            el.set("class", (el.get("class", "") + " fg-shape").strip())
            el.set("style", ";".join(filter(None, [el.get("style", ""), anim])))
            order += 1
        elif tag == "text":
            el.set("class", (el.get("class", "") + " fg-text").strip())
            el.set("style", ";".join(filter(None, [
                el.get("style", ""), f"animation:fg-fade {fill_fade:g}s ease {delay + duration:.3f}s forwards"])))
            order += 1
    css = ET.Element(f"{{{SVG_NS}}}style")
    css.text = (
        ".fg-shape{stroke-dasharray:1 1;stroke-dashoffset:1;fill-opacity:0}"
        ".fg-text{opacity:0}"
        "@keyframes fg-draw{to{stroke-dashoffset:0}}"
        "@keyframes fg-fill{to{fill-opacity:1}}"
        "@keyframes fg-fill-ghost{to{fill-opacity:1;stroke-opacity:0}}"
        "@keyframes fg-fade{to{opacity:1}}"
    )
    root.insert(0, css)
    return to_svg(root)


# ── Forge: the original SVG plus pending edits ─────────────────────────────
class Forge:
    """Hold one generated SVG and apply palette, layer, and text edits on demand."""

    def __init__(self, svg: str, k: int = 8):
        self.root = parse_svg(svg)
        for i, el in enumerate(self.root.iter()):
            el.set("data-fg", str(i))
        self.counts = color_counts(self.root)
        self.layers = self._find_layers()
        # (element id, lines joined by " | ") for every <text> the model emitted
        self.texts = [(el.get("data-fg"), " | ".join(text_lines(el))) for el in self.root.iter()
                      if local(el.tag) == "text" and element_text(el)]
        self.hidden: set[str] = set()
        self.text_edits: dict[str, str] = {}
        self.set_k(k)

    def _find_layers(self) -> dict[str, list[str]]:
        """Top-level groups named by the model (e.g. 'background', 'sun') become layers."""
        layers: dict[str, list[str]] = {}
        for child in self.root:
            tag = local(child.tag)
            if tag in NON_VISUAL:
                continue
            name = child.get("id") if tag == "g" and child.get("id") else f"({tag})"
            layers.setdefault(name, []).append(child.get("data-fg"))
        return layers

    # palette ──
    def set_k(self, k: int) -> None:
        self.reps, self.cluster_of = cluster_palette(self.counts, k)
        self.targets = list(self.reps)

    def apply_preset(self, name: str) -> None:
        self.targets = [PRESETS[name](hx) for hx in self.reps]

    def color_mapping(self) -> dict[str, str]:
        """Shift each original color by its cluster's offset, keeping subtle shading."""
        mapping = {}
        for hx, j in self.cluster_of.items():
            if self.targets[j] == self.reps[j]:
                continue
            delta = hex_to_rgb(self.targets[j]) - hex_to_rgb(self.reps[j])
            mapping[hx] = rgb_to_hex(hex_to_rgb(hx) + delta)
        return mapping

    # output ──
    def render(self) -> str:
        root = deepcopy(self.root)
        by_id = {el.get("data-fg"): el for el in root.iter()}
        mapping = self.color_mapping()
        if mapping:
            map_colors(root, lambda hx: mapping.get(hx, hx))
        for name in self.hidden:
            for fid in self.layers.get(name, []):
                by_id[fid].set("display", "none")
        for fid, text in self.text_edits.items():
            set_text_lines(by_id[fid], [line.strip() for line in text.split("|")])
        for el in root.iter():
            el.attrib.pop("data-fg", None)
        return to_svg(root)

    @property
    def n_elements(self) -> int:
        return sum(1 for el in self.root.iter() if local(el.tag) in DRAWABLE | {"text"})
