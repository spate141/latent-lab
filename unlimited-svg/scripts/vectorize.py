"""Image → SVG through the vLLM server: upstream's preprocessing, a streaming client, and a result cache."""
import base64
import hashlib
import io
import json
import time
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display
from openai import OpenAI
from PIL import Image, ImageOps

from .svg_tools import extract_svg, fit_to_source


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, (255, 255, 255))
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return image.convert("RGB")


def prepare_image(path: Path, canvas: int = 2048, pad_color=(127, 127, 127)) -> tuple[Image.Image, Image.Image]:
    """Return (source, padded): the upright RGB image and its gray-padded square model input."""
    source = flatten_alpha(ImageOps.exif_transpose(Image.open(path)))
    padded = ImageOps.pad(source, (canvas, canvas), method=Image.Resampling.BICUBIC, color=pad_color)
    return source, padded


class Vectorizer:
    """Configured once; call it with an image path to get {path, source, svg, meta}."""

    def __init__(self, client: OpenAI, served_name: str, cache_dir: Path, revision: str,
                 prompt: str = "<image> SVG:", max_new_tokens: int = 30000, seed: int = 0,
                 canvas: int = 2048, pad_color=(127, 127, 127)):
        self.client, self.served_name = client, served_name
        self.cache_dir, self.revision, self.prompt = Path(cache_dir), revision, prompt
        self.max_new_tokens, self.seed = max_new_tokens, seed
        self.canvas, self.pad_color = canvas, pad_color

    def cache_key(self, padded: Image.Image, temperature: float) -> str:
        h = hashlib.sha256(padded.tobytes())
        seed = self.seed if temperature > 0 else "-"
        h.update(f"vllm|{self.revision}|{self.max_new_tokens}|t={temperature}|seed={seed}".encode())
        return h.hexdigest()[:16]

    def __call__(self, path: Path, temperature: float = 0.0, force: bool = False, quiet: bool = False) -> dict:
        """Run Unlimited-SVG once on an image (or load the cached result)."""
        path = Path(path)
        source, padded = prepare_image(path, self.canvas, self.pad_color)
        key = self.cache_key(padded, temperature)
        svg_file, raw_file, meta_file = (self.cache_dir / f"{path.stem}_{key}{ext}"
                                         for ext in (".svg", ".txt", ".json"))

        if svg_file.exists() and meta_file.exists() and not force:
            meta = json.loads(meta_file.read_text()) | {"cached": True}
            return {"path": path, "source": source, "svg": svg_file.read_text(), "meta": meta}

        progress = widgets.HTML()
        if not quiet:
            display(progress)

        def on_update(tokens, seconds, done):
            state = "✓ done" if done else "writing SVG…"
            progress.value = (f'<span style="font-family:monospace">{state} {tokens:,} tokens · '
                              f'{tokens / max(seconds, 1e-6):.0f} tok/s · {seconds:.1f}s</span>')

        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        image_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        pieces, chunks, usage, finish = [], 0, None, None
        started = last_update = time.perf_counter()
        stream = self.client.chat.completions.create(
            model=self.served_name,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": self.prompt},
            ]}],
            temperature=temperature, top_p=1, max_tokens=self.max_new_tokens, stream=True,
            stream_options={"include_usage": True},
            seed=self.seed if temperature > 0 else None,
            extra_body={"top_k": 0, "repetition_penalty": 1},
        )
        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.choices:
                choice = chunk.choices[0]
                if choice.delta and choice.delta.content:
                    pieces.append(choice.delta.content)
                    chunks += 1                       # one streamed chunk is about one token
                finish = choice.finish_reason or finish
            now = time.perf_counter()
            if now - last_update >= 0.25:
                last_update = now
                on_update(chunks, now - started, False)
        raw = "".join(pieces)
        tokens = usage.completion_tokens if usage else chunks
        seconds = time.perf_counter() - started
        on_update(tokens, seconds, True)
        raw_file.write_text(raw)
        if finish == "length":
            raise RuntimeError(f"The SVG hit MAX_NEW_TOKENS ({self.max_new_tokens:,}) and is incomplete. "
                               "For photos, raise TEMPERATURE to 0.5–0.8 to avoid loops.")
        svg = fit_to_source(extract_svg(raw), source.width, source.height)   # raises if incomplete
        meta = {
            "image": path.name, "width": source.width, "height": source.height,
            "temperature": temperature, "tokens": tokens, "seconds": round(seconds, 2),
            "backend": "vllm", "revision": self.revision,
        }
        svg_file.write_text(svg)
        meta_file.write_text(json.dumps(meta, indent=2))
        return {"path": path, "source": source, "svg": svg, "meta": meta | {"cached": False}}
