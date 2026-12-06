"""Command-line entry points used by vectorize.sh: start the server, vectorize one image, stop.

    python -m scripts.cli start
    python -m scripts.cli vectorize path/to/image.png [--animated] [--force]
    python -m scripts.cli stop

Settings match the notebook's defaults (best of 17 candidates).
"""
import argparse
import sys
from pathlib import Path

from .server import VLLMServer, patch_vllm_processor
from .svg_tools import Forge, add_draw_on
from .vectorize import DEFAULT_SAMPLING, Vectorizer

ROOT = Path(__file__).resolve().parent.parent           # unlimited-svg/
OUTPUT_DIR = ROOT / "outputs" / "vector_forge"
MODEL_ID = "baidu/Unlimited-SVG"
MODEL_REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
SERVED_NAME = "Unlimited-SVG"
HOST, PORT = "127.0.0.1", 10000
SAMPLING = DEFAULT_SAMPLING


def make_server() -> VLLMServer:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return VLLMServer(MODEL_ID, MODEL_REVISION, SERVED_NAME, HOST, PORT,
                      gpu_memory_utilization=0.8, max_model_len=32768,
                      log_path=OUTPUT_DIR / "vllm_server.log", pid_path=OUTPUT_DIR / "vllm_server.pid",
                      max_num_seqs=sum(SAMPLING.values()))


def cmd_start(args) -> int:
    patch_vllm_processor()
    make_server().start(stop_at_exit=False, text_progress=True)
    return 0


def cmd_stop(args) -> int:
    make_server().stop()
    return 0


def cmd_vectorize(args) -> int:
    image = Path(args.image).expanduser().resolve()
    server = make_server()
    if not server.ready():
        print(f"No vLLM server answering at {server.base_url}. Run: python -m scripts.cli start", file=sys.stderr)
        return 1
    cache = OUTPUT_DIR / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    vectorize = Vectorizer(server.client(), SERVED_NAME, cache, MODEL_REVISION)
    result = vectorize(image, sampling=SAMPLING, force=args.force, text_progress=True)
    meta = result["meta"]

    svg_path = image.with_name(f"{image.stem}.svg")
    svg_path.write_text(result["svg"])
    written = [svg_path]
    if args.animated:
        anim_path = image.with_name(f"{image.stem}_animated.svg")
        anim_path.write_text(add_draw_on(result["svg"]))
        written.append(anim_path)

    took = "from cache" if meta["cached"] else f"{meta['seconds']:.1f}s"
    greedy = f" (greedy alone: {meta['greedy_score']:.2f})" if meta.get("greedy_score") is not None else ""
    print(f"  ✓ best of {meta['valid']}/{meta['candidates']} candidates · {took} · "
          f"match error {meta['score']:.2f}{greedy} · {Forge(result['svg']).n_elements} shapes")
    for path in written:
        print(f"  → {path}  ({path.stat().st_size / 1024:.1f} KB)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("start", help="patch vLLM and start the server (stays running)").set_defaults(fn=cmd_start)
    sub.add_parser("stop", help="stop the server").set_defaults(fn=cmd_stop)
    vec = sub.add_parser("vectorize", help="write <image>.svg (and <image>_animated.svg) next to the image")
    vec.add_argument("image")
    vec.add_argument("--animated", action="store_true", help="also write the draw-on animated SVG")
    vec.add_argument("--force", action="store_true", help="ignore the cache and regenerate")
    vec.set_defaults(fn=cmd_vectorize)
    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
