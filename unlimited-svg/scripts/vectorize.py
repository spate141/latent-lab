"""Image → SVG through the vLLM server: upstream's preprocessing, best-of-N sampling, and a result cache.

One call samples several candidate SVGs (all generated at once, batched by vLLM), renders each,
scores it against the source image with `match_score`, and keeps the closest.
"""
import base64
import hashlib
import io
import json
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display
from openai import OpenAI
from PIL import Image, ImageOps

from .svg_tools import extract_svg, fit_to_source, match_score

# temperature → number of candidates. 0.0 is upstream's greedy decode (one is enough: it is
# deterministic). The sampled ones give the model several tries at the regions greedy gets wrong.
DEFAULT_SAMPLING = {0.0: 1, 0.3: 8, 0.6: 8}

# A candidate that runs far past the others is almost always stuck in a repetition loop. Once a
# few candidates have finished, any still running past FACTOR × their median length (and past
# FLOOR tokens) is stopped, instead of burning tokens up to MAX_NEW_TOKENS.
LOOP_GUARD_MIN_FINISHED = 3
LOOP_GUARD_FACTOR = 4
LOOP_GUARD_FLOOR = 4000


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
    """Configured once; call it with an image path to get {path, source, svg, meta, candidates}."""

    def __init__(self, client: OpenAI, served_name: str, cache_dir: Path, revision: str,
                 prompt: str = "<image> SVG:", max_new_tokens: int = 30000, seed: int = 0,
                 canvas: int = 2048, pad_color=(127, 127, 127)):
        self.client, self.served_name = client, served_name
        self.cache_dir, self.revision, self.prompt = Path(cache_dir), revision, prompt
        self.max_new_tokens, self.seed = max_new_tokens, seed
        self.canvas, self.pad_color = canvas, pad_color

    @staticmethod
    def _plan(sampling: dict) -> list[tuple[float, int]]:
        plan = sorted((float(t), int(n)) for t, n in sampling.items() if int(n) > 0)
        if not plan:
            raise ValueError("SAMPLING needs at least one temperature with a count above 0.")
        return [(t, 1 if t == 0 else n) for t, n in plan]          # greedy repeats are identical

    def cache_key(self, padded: Image.Image, plan: list[tuple[float, int]]) -> str:
        h = hashlib.sha256(padded.tobytes())
        h.update(f"vllm|{self.revision}|{self.max_new_tokens}|seed={self.seed}|{plan}|score=v1|guard=v1".encode())
        return h.hexdigest()[:16]

    def _request(self, messages: list, temperature: float, seed: int | None, state: dict, lock) -> dict:
        """Stream one candidate. Stops early if it runs far past the others (a repetition loop)."""
        stream = self.client.chat.completions.create(
            model=self.served_name, messages=messages,
            temperature=temperature, top_p=1, max_tokens=self.max_new_tokens, stream=True,
            stream_options={"include_usage": True}, seed=seed,
            extra_body={"top_k": 0, "repetition_penalty": 1},
        )
        pieces, finish, usage = [], None, None
        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            for choice in chunk.choices:
                if choice.delta and choice.delta.content:
                    pieces.append(choice.delta.content)      # one streamed chunk is about one token
                    with lock:
                        state["tokens"] += 1
                finish = choice.finish_reason or finish
            if finish is None and len(pieces) > state["limit"]:
                finish = "looping"
                stream.close()                               # closing the stream aborts it in vLLM
                break
        with lock:
            state["done"] += 1
            state["usage"] += usage.completion_tokens if usage else len(pieces)
            if finish == "stop":
                state["lengths"].append(len(pieces))
        return {"raw": "".join(pieces), "finish": finish, "temperature": temperature, "tokens": len(pieces)}

    def __call__(self, path: Path, sampling: dict | None = None, force: bool = False, quiet: bool = False,
                 text_progress: bool = False) -> dict:
        """Vectorize an image (or load the cached result). `sampling` maps temperature → candidates.

        quiet=True shows no progress; text_progress=True prints it to the terminal instead of a widget.
        """
        path = Path(path)
        plan = self._plan(sampling or DEFAULT_SAMPLING)
        jobs = [(t, None if t == 0 else self.seed + i) for t, n in plan for i in range(n)]
        total = len(jobs)
        source, padded = prepare_image(path, self.canvas, self.pad_color)
        key = self.cache_key(padded, plan)
        svg_file, cand_file, meta_file = (self.cache_dir / f"{path.stem}_{key}{ext}"
                                          for ext in (".svg", "_candidates.json", ".json"))

        if svg_file.exists() and meta_file.exists() and cand_file.exists() and not force:
            meta = json.loads(meta_file.read_text()) | {"cached": True}
            return {"path": path, "source": source, "svg": svg_file.read_text(), "meta": meta,
                    "candidates": json.loads(cand_file.read_text())}

        progress = widgets.HTML()
        if not quiet and not text_progress:
            display(progress)

        def show(status: str, seconds: float):
            line = (f'{status} · {state["done"]}/{total} candidates · {state["tokens"]:,} tokens · '
                    f'{state["tokens"] / max(seconds, 1e-6):.0f} tok/s · {seconds:.1f}s')
            progress.value = f'<span style="font-family:monospace">{line}</span>'
            if text_progress and not quiet:
                print(f"\r  {line}   ", end="", flush=True)

        buf = io.BytesIO()
        padded.save(buf, format="PNG")
        image_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_url}},
            {"type": "text", "text": self.prompt},
        ]}]

        # every candidate is its own request, all sent at once, so vLLM decodes them in one batch
        state = {"tokens": 0, "done": 0, "usage": 0, "lengths": [], "limit": self.max_new_tokens}
        lock = threading.Lock()
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=total) as pool:
            futures = [pool.submit(self._request, messages, t, seed, state, lock) for t, seed in jobs]
            while True:
                finished, pending = wait(futures, timeout=0.25, return_when=FIRST_EXCEPTION)
                with lock:
                    if len(state["lengths"]) >= LOOP_GUARD_MIN_FINISHED:
                        typical = sorted(state["lengths"])[len(state["lengths"]) // 2]
                        state["limit"] = min(self.max_new_tokens,
                                             max(LOOP_GUARD_FLOOR, LOOP_GUARD_FACTOR * typical))
                show("writing SVGs…", time.perf_counter() - started)
                if not pending or any(f.exception() for f in finished):
                    break
            raw_candidates = [f.result() for f in futures]               # re-raises a request error
        seconds = time.perf_counter() - started
        tokens = state["usage"] or state["tokens"]

        show("scoring…", seconds)
        candidates = []
        for c in raw_candidates:
            entry = {"temperature": c["temperature"], "tokens": c["tokens"], "svg": None, "score": None}
            if c["finish"] == "length":
                entry["error"] = "hit MAX_NEW_TOKENS"
            elif c["finish"] == "looping":
                entry["error"] = "stopped: looping"
            else:
                try:
                    entry["svg"] = fit_to_source(extract_svg(c["raw"]), source.width, source.height)
                    entry["score"] = round(match_score(entry["svg"], source), 3)
                except Exception as e:                      # incomplete or malformed SVG
                    entry["error"] = type(e).__name__
            candidates.append(entry)
        valid = sorted((c for c in candidates if c["score"] is not None), key=lambda c: c["score"])
        invalid = [c for c in candidates if c["score"] is None]
        if not valid:
            raise RuntimeError(f"None of the {total} candidates is a complete SVG "
                               f"({', '.join(sorted({c['error'] for c in invalid}))}). "
                               "For photos, add higher temperatures (0.6–0.8) to SAMPLING.")
        if text_progress and not quiet:
            print()
        best = valid[0]
        greedy = next((c for c in valid if c["temperature"] == 0), None)
        progress.value = (f'<span style="font-family:monospace">✓ {len(valid)}/{total} valid candidates · '
                          f'{tokens:,} tokens · {seconds:.1f}s · best error {best["score"]:.2f} '
                          f'(t={best["temperature"]})</span>')

        meta = {
            "image": path.name, "width": source.width, "height": source.height,
            "sampling": plan, "candidates": total, "valid": len(valid),
            "temperature": best["temperature"], "score": best["score"],
            "greedy_score": greedy["score"] if greedy else None,
            "tokens": tokens, "seconds": round(seconds, 2),
            "backend": "vllm", "revision": self.revision,
        }
        ranked = valid + invalid
        svg_file.write_text(best["svg"])
        cand_file.write_text(json.dumps(ranked))
        meta_file.write_text(json.dumps(meta, indent=2))
        return {"path": path, "source": source, "svg": best["svg"], "meta": meta | {"cached": False},
                "candidates": ranked}
