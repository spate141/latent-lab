"""The notebook's interactive panels and figures. Each `show_*` function builds, displays and returns its panel."""
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from PIL import Image

from .display import img_tag, panel, png_data_uri, stats_card, svg_data_uri
from .svg_tools import PRESETS, Forge, add_draw_on, rasterize, zoom_svg

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def list_images(folder: Path) -> list[Path]:
    return [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in IMAGE_EXTS]


# ── Static figures (render on GitHub, need no GPU) ─────────────────────────
def show_examples(examples_dir: Path) -> None:
    """Input rasters (top) and their committed Unlimited-SVG results (bottom)."""
    inputs = [p for p in list_images(examples_dir) if (examples_dir / f"{p.stem}.svg").exists()]
    if not inputs:
        print("No committed examples yet. Run the optional batch cell near the end to create them.")
        return
    fig, axes = plt.subplots(2, len(inputs), figsize=(5.2 * len(inputs), 10.4))
    axes = np.array(axes).reshape(2, -1)
    for col, source_path in enumerate(inputs):
        raw_source = Image.open(source_path).convert("RGBA")       # transparency shown on white
        source = Image.alpha_composite(Image.new("RGBA", raw_source.size, "white"), raw_source).convert("RGB")
        svg = (examples_dir / f"{source_path.stem}.svg").read_text()
        axes[0, col].imshow(source)
        axes[0, col].set_title(f"{source_path.name} · {source.width}×{source.height} raster", fontsize=11)
        axes[1, col].imshow(rasterize(svg, 1024, background="white"))
        axes[1, col].set_title(f"{source_path.stem}.svg · {len(svg) / 1024:.1f} KB · "
                               f"{Forge(svg).n_elements} shapes", fontsize=11)
        for ax in axes[:, col]:
            ax.axis("off")
    for row, label in enumerate(("INPUT", "UNLIMITED-SVG")):
        axes[row, 0].text(-0.06, 0.5, label, transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="right", fontsize=13, weight="bold")
    plt.tight_layout()
    plt.show()


def show_scale_proof(svg: str, cx: float, cy: float) -> None:
    """The same SVG rendered 64 px wide and 4096 px wide (512 px crop around cx, cy)."""
    tiny = rasterize(svg, 64, background="white")
    huge = rasterize(svg, 4096, background="white")
    x = min(max(round(cx * huge.width), 256), huge.width - 256)
    y = min(max(round(cy * huge.height), 256), huge.height - 256)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5.5))
    ax1.imshow(tiny, interpolation="nearest")
    ax1.set_title(f"64 px wide (shown enlarged: {tiny.width}×{tiny.height} pixels)")
    ax2.imshow(huge.crop((x - 256, y - 256, x + 256, y + 256)))
    ax2.set_title(f"512 px crop of the {huge.width}×{huge.height} render")
    for ax in (ax1, ax2):
        ax.axis("off")
    plt.tight_layout()
    plt.show()


# ── Input ──────────────────────────────────────────────────────────────────
class ImagePicker:
    """Dropdown over examples/ (plus INPUT_IMAGE) and an upload button. `.value` is the chosen path."""

    def __init__(self, examples_dir: Path, upload_dir: Path, default: Path):
        self.upload_dir = Path(upload_dir)
        default = Path(default)
        options = [(p.name, p) for p in list_images(examples_dir)]
        if default not in [p for _, p in options]:
            options.insert(0, (f"INPUT_IMAGE: {default.name}", default))
        self.dropdown = widgets.Dropdown(options=options, value=default, description="Image",
                                         layout=widgets.Layout(width="420px"))
        self.uploader = widgets.FileUpload(accept="image/*", multiple=False, description="Upload")
        self.thumb = widgets.HTML()
        self.dropdown.observe(self._show_thumb, names="value")
        self.uploader.observe(self._on_upload, names="value")
        self._show_thumb()
        self.widget = widgets.VBox([widgets.HBox([self.dropdown, self.uploader]), self.thumb])

    @property
    def value(self) -> Path:
        return self.dropdown.value

    def _show_thumb(self, change=None):
        im = Image.open(self.dropdown.value)
        im.thumbnail((260, 260))
        self.thumb.value = img_tag(png_data_uri(im), im.width)

    def _on_upload(self, change):
        for item in self.uploader.value:                      # ipywidgets 8: tuple of dicts
            path = self.upload_dir / Path(item["name"]).name
            path.write_bytes(bytes(item["content"]))
            self.dropdown.options = [*self.dropdown.options, (f"upload: {path.name}", path)]
            self.dropdown.value = path


def show_picker(examples_dir: Path, upload_dir: Path, default: Path) -> ImagePicker:
    picker = ImagePicker(examples_dir, upload_dir, default)
    display(picker.widget)
    return picker


def show_result(result: dict, forge: Forge) -> None:
    """Stats card plus the input raster next to the model's SVG."""
    meta = result["meta"]
    source_png_kb = len(png_data_uri(result["source"])) * 3 / 4 / 1024
    display(stats_card({
        "time": "cached" if meta["cached"] else f"{meta['seconds']:.1f} s",
        "candidates": f"{meta['valid']}/{meta['candidates']} valid",
        "match error": f"{meta['score']:.2f}" + (f" (greedy {meta['greedy_score']:.2f})"
                                                 if meta.get("greedy_score") is not None else ""),
        "tokens": f"{meta['tokens']:,}",
        "speed": f"{meta['tokens'] / meta['seconds']:.0f} tok/s",
        "shapes": forge.n_elements,
        "named layers": len(forge.layers),
        "colors": len(forge.counts),
        "text runs": len(forge.texts),
        "svg size": f"{len(result['svg']) / 1024:.1f} KB",
        "png size": f"{source_png_kb:.0f} KB",
        "input": f"{meta['width']}×{meta['height']}",
        "best temperature": meta["temperature"],
    }))
    preview = result["source"].copy()
    preview.thumbnail((760, 760))                                   # keeps the saved notebook small
    display(HTML(
        panel("Input raster", img_tag(png_data_uri(preview), 380))
        + panel("Unlimited-SVG output", img_tag(svg_data_uri(result["svg"]), 380))
    ))
    print("Layers the model named:", ", ".join(forge.layers))
    show_candidates(result["candidates"])


def show_candidates(candidates: list[dict], thumb: int = 132) -> None:
    """Every candidate, best first, with its match error (lower is closer to the source)."""
    cells = []
    for rank, c in enumerate(candidates):
        if c["svg"] is None:
            body = (f'<div style="width:{thumb}px;height:{thumb * 2 // 3}px;display:flex;align-items:center;'
                    f'justify-content:center;color:#94a3b8;font-size:11px">{c.get("error", "invalid")}</div>')
            label = f't={c["temperature"]} · invalid'
        else:
            body = img_tag(svg_data_uri(c["svg"]), thumb)
            label = f'{"★ " if rank == 0 else ""}{c["score"]:.2f} · t={c["temperature"]}'
        border = "#22c55e" if rank == 0 else "#334155"
        cells.append(f'<div style="border:2px solid {border};border-radius:8px;padding:4px;text-align:center">'
                     f'{body}<div style="font:11px monospace;color:#64748b;margin-top:3px">{label}</div></div>')
    display(HTML('<div style="font-weight:600;margin:10px 0 6px">All candidates, best first '
                 '(match error: lower is closer to the input)</div>'
                 f'<div style="display:flex;flex-wrap:wrap;gap:8px">{"".join(cells)}</div>'))


def show_code(svg: str, n: int = 28) -> None:
    lines = svg.splitlines()
    print("\n".join(lines[:n]) + (f"\n… {len(lines) - n} more lines" if len(lines) > n else ""))


# ── Infinite zoom test ─────────────────────────────────────────────────────
class ZoomTest:
    """Raster crop (nearest-neighbor) beside the SVG cropped by viewBox. `.center` is (cx, cy) in 0–1."""

    def __init__(self, result: dict, zoom: float = 8, cx: float = 0.46, cy: float = 0.6, view: int = 400):
        self.result, self.view_px = result, view
        self.zoom = widgets.FloatLogSlider(value=zoom, base=2, min=0, max=5, step=0.25, description="Zoom ×",
                                           readout_format=".1f", continuous_update=True)
        self.cx = widgets.FloatSlider(value=cx, min=0, max=1, step=0.01, description="Center x")
        self.cy = widgets.FloatSlider(value=cy, min=0, max=1, step=0.01, description="Center y")
        self.view = widgets.HTML()
        for w in (self.zoom, self.cx, self.cy):
            w.observe(self.update, names="value")
        self.update()
        self.widget = widgets.VBox([widgets.HBox([self.zoom, self.cx, self.cy]), self.view])

    @property
    def center(self) -> tuple[float, float]:
        return self.cx.value, self.cy.value

    def update(self, change=None):
        svg_crop, (l, t, r, b) = zoom_svg(self.result["svg"], self.zoom.value, self.cx.value, self.cy.value,
                                          self.view_px)
        src = self.result["source"]
        box = (round(l * src.width), round(t * src.height),
               max(round(r * src.width), round(l * src.width) + 1),
               max(round(b * src.height), round(t * src.height) + 1))
        crop = src.crop(box)
        shown = crop.resize((self.view_px, round(self.view_px * crop.height / crop.width)),
                            Image.Resampling.NEAREST)
        self.view.value = (
            panel(f"Raster ({crop.width}×{crop.height} source pixels)",
                  img_tag(png_data_uri(shown), self.view_px, pixelated=True))
            + panel(f"SVG at {self.zoom.value:.1f}×", img_tag(svg_data_uri(svg_crop), self.view_px))
        )


def show_zoom(result: dict, **kwargs) -> ZoomTest:
    zoom = ZoomTest(result, **kwargs)
    display(zoom.widget)
    return zoom


# ── Studio: palette, layers, text ──────────────────────────────────────────
class Studio:
    """Tabs that edit `forge` in place, with a live preview."""

    def __init__(self, forge: Forge, max_text_fields: int = 30):
        self.forge = forge
        self.preview, self.info = widgets.HTML(), widgets.HTML()
        tabs = widgets.Tab(children=[self._palette_tab(), self._layers_tab(), self._text_tab(max_text_fields)])
        for i, title in enumerate(["Palette", "Layers", f"Text ({len(forge.texts)})"]):
            tabs.set_title(i, title)
        self.refresh()
        self.widget = widgets.HBox([tabs, widgets.VBox([self.preview, self.info])],
                                   layout=widgets.Layout(align_items="flex-start", gap="18px"))

    def refresh(self, change=None):
        svg = self.forge.render()
        hidden = f" · hidden: {', '.join(sorted(self.forge.hidden))}" if self.forge.hidden else ""
        self.preview.value = img_tag(svg_data_uri(svg), 460)
        self.info.value = f'<span style="color:#94a3b8;font-size:12px">{len(svg) / 1024:.1f} KB{hidden}</span>'

    def _palette_tab(self):
        forge = self.forge
        n_colors = len(forge.counts)
        self.k = widgets.IntSlider(value=min(8, max(2, n_colors)), min=1, max=max(2, min(16, n_colors)),
                                   description="Swatches")
        self.preset = widgets.ToggleButtons(options=list(PRESETS), value="Original",
                                            style={"button_width": "92px"})
        self.swatches = widgets.VBox()

        def on_k(change):
            forge.set_k(change["new"])
            forge.apply_preset(self.preset.value)
            self._build_swatches()
            self.refresh()

        def on_preset(change):
            forge.apply_preset(change["new"])
            self._build_swatches()
            self.refresh()

        self.k.observe(on_k, names="value")
        self.preset.observe(on_preset, names="value")
        forge.set_k(self.k.value)
        self._build_swatches()
        return widgets.VBox([self.k, self.preset, self.swatches])

    def _build_swatches(self):
        forge, rows = self.forge, []
        for j, rep in enumerate(forge.reps):
            n = sum(1 for c in forge.cluster_of.values() if c == j)
            picker = widgets.ColorPicker(value=forge.targets[j], concise=False, layout=widgets.Layout(width="200px"))

            def on_pick(change, j=j):
                forge.targets[j] = change["new"]
                self.refresh()

            picker.observe(on_pick, names="value")
            chip = widgets.HTML(f'<span style="display:inline-block;width:22px;height:22px;border-radius:5px;'
                                f'background:{rep};border:1px solid #64748b;vertical-align:middle"></span> '
                                f'<span style="font-size:12px;color:#94a3b8">{n} color{"s" * (n > 1)}</span>')
            rows.append(widgets.HBox([chip, picker]))
        self.swatches.children = rows

    def _layers_tab(self):
        forge, boxes = self.forge, []
        for name in forge.layers:
            box = widgets.Checkbox(value=True, description=name, indent=False)

            def on_layer(change, name=name):
                (forge.hidden.discard if change["new"] else forge.hidden.add)(name)
                self.refresh()

            box.observe(on_layer, names="value")
            boxes.append(box)
        show_all = widgets.Button(description="Show all", layout=widgets.Layout(width="100px"))
        show_all.on_click(lambda _: [setattr(b, "value", True) for b in boxes])
        return widgets.VBox([show_all, widgets.GridBox(boxes, layout=widgets.Layout(
            grid_template_columns="repeat(2, 220px)"))])

    def _text_tab(self, max_fields: int):
        forge, fields = self.forge, []
        for fid, original in forge.texts[:max_fields]:
            field = widgets.Text(value=original, layout=widgets.Layout(width="380px"))

            def on_text(change, fid=fid, original=original):
                if change["new"] == original:
                    forge.text_edits.pop(fid, None)
                else:
                    forge.text_edits[fid] = change["new"]
                self.refresh()

            field.observe(on_text, names="value")
            fields.append(field)
        return widgets.VBox(fields or [widgets.HTML(
            "<i>The model emitted no &lt;text&gt; elements for this image; any lettering was drawn as paths.</i>")])


def show_studio(forge: Forge) -> Studio:
    studio = Studio(forge)
    display(studio.widget)
    return studio


# ── Draw-on animation ──────────────────────────────────────────────────────
class Animator:
    """CSS draw-on animation of the current studio edit. `.current_svg()` returns the animated file."""

    def __init__(self, forge: Forge, duration: float = 1.2, stagger: float = 0.08):
        self.forge, self._nonce = forge, 0
        self.duration = widgets.FloatSlider(value=duration, min=0.2, max=4, step=0.1, description="Stroke (s)")
        self.stagger = widgets.FloatSlider(value=stagger, min=0, max=0.5, step=0.01, description="Stagger (s)")
        replay = widgets.Button(description="▶ Replay", button_style="warning")
        self.view, self.info = widgets.HTML(), widgets.HTML()
        for w in (self.duration, self.stagger):
            w.observe(self.play, names="value")
        replay.on_click(self.play)
        self.play()
        self.widget = widgets.VBox([widgets.HBox([self.duration, self.stagger, replay]), self.view, self.info])

    def current_svg(self) -> str:
        return add_draw_on(self.forge.render(), self.duration.value, self.stagger.value)

    def play(self, change=None):
        self._nonce += 1                     # a changed data URI makes the browser restart the animation
        svg = self.current_svg().replace("</svg>", f"<!-- replay {self._nonce} --></svg>")
        total = self.forge.n_elements * self.stagger.value + self.duration.value + 0.6
        self.view.value = img_tag(svg_data_uri(svg), 460)
        self.info.value = (f'<span style="color:#94a3b8;font-size:12px">≈ {total:.1f} s total · '
                           f'{self.forge.n_elements} shapes</span>')


def show_animator(forge: Forge) -> Animator:
    animator = Animator(forge)
    display(animator.widget)
    return animator


# ── Export ─────────────────────────────────────────────────────────────────
class Exporter:
    """Write the edited SVG, the animated SVG and a PNG to the output folder."""

    def __init__(self, result: dict, forge: Forge, animator: Animator, output_dir: Path, root: Path):
        self.result, self.forge, self.animator = result, forge, animator
        self.output_dir, self.root = Path(output_dir), Path(root)
        self.png_size = widgets.Dropdown(options=[256, 512, 1024, 2048, 4096], value=2048, description="PNG width")
        self.transparent = widgets.Checkbox(value=False, description="Transparent PNG")
        self.log = widgets.HTML()
        button = widgets.Button(description="💾 Export", button_style="success")
        button.on_click(self.export_all)
        self.widget = widgets.VBox([widgets.HBox([self.png_size, self.transparent, button]), self.log])

    def export_all(self, _=None) -> dict:
        stem = self.result["path"].stem
        svg = self.forge.render()
        files = {
            "svg": self.output_dir / f"{stem}_forge.svg",
            "animated": self.output_dir / f"{stem}_forge_animated.svg",
            "png": self.output_dir / f"{stem}_forge_{self.png_size.value}.png",
        }
        files["svg"].write_text(svg)
        files["animated"].write_text(self.animator.current_svg())
        background = None if self.transparent.value else "white"
        rasterize(svg, self.png_size.value, background=background).save(files["png"])
        rows = "".join(f"<li><code>{p.relative_to(self.root)}</code> · {p.stat().st_size / 1024:.1f} KB</li>"
                       for p in files.values())
        self.log.value = f"<ul style='margin:4px 0'>{rows}</ul>"
        return files


def show_exporter(result: dict, forge: Forge, animator: Animator, output_dir: Path, root: Path) -> Exporter:
    exporter = Exporter(result, forge, animator, output_dir, root)
    exporter.export_all()
    display(exporter.widget)
    return exporter


# ── Batch ──────────────────────────────────────────────────────────────────
def rebuild_examples(vectorize, examples_dir: Path, sampling: dict | None = None) -> None:
    """Vectorize every image in examples/ and write <stem>.svg and <stem>_animated.svg next to it."""
    for sample in list_images(examples_dir):
        res = vectorize(sample, sampling=sampling)
        (examples_dir / f"{sample.stem}.svg").write_text(res["svg"])
        (examples_dir / f"{sample.stem}_animated.svg").write_text(add_draw_on(res["svg"]))
        m = res["meta"]
        print(f"{sample.name:12s} error {m['score']:5.2f} (greedy {m['greedy_score'] or float('nan'):5.2f})"
              f"  {m['valid']}/{m['candidates']} valid  {m['tokens']:>6,} tokens  {m['seconds']:>6.1f}s"
              f"  {'(cache)' if m['cached'] else ''}")
