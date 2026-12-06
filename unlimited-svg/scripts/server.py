"""Run Unlimited-SVG behind upstream's vLLM server: GPU facts, the processor patch, start and stop."""
import atexit
import html
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import ipywidgets as widgets
import psutil
import requests
from huggingface_hub import constants as hf_constants
from huggingface_hub import snapshot_download
from IPython.display import display
from openai import OpenAI


def gpu_query(fields: str) -> list[str] | None:
    """Read GPU facts with nvidia-smi, so the kernel itself never touches CUDA. None if no GPU."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return [v.strip() for v in out.splitlines()[0].split(",")]


def print_environment(examples_dir: Path) -> None:
    """Print Python, GPU, and vLLM facts in the notebook's `Key : value` style."""
    import platform

    print(f"Python      : {platform.python_version()}")
    print(f"Environment : {sys.prefix}")
    gpu = gpu_query("name,memory.total,driver_version")
    if gpu:
        print(f"GPU         : {gpu[0]}")
        print(f"VRAM        : {int(gpu[1]) / 1024:.1f} GB")
        print(f"Driver      : {gpu[2]}")
    else:
        print("WARNING: nvidia-smi failed. The static examples will render, but the model needs an NVIDIA GPU.")
    print(f"vLLM        : {'installed' if importlib.util.find_spec('vllm') else 'MISSING (see README)'}")
    if not examples_dir.exists():
        print(f"WARNING: {examples_dir} not found. Launch Jupyter from the unlimited-svg/ folder.")


def cache_status(model_id: str) -> None:
    """Report whether the model weights are already in the Hugging Face cache."""
    hf_cache = Path(os.environ.get("HF_HOME", hf_constants.HF_HOME)) / "hub"
    model_cache = hf_cache / f"models--{model_id.replace('/', '--')}"
    print(f"HF cache    : {hf_cache}")
    if model_cache.exists():
        # count blobs only: snapshot entries are symlinks to the same files
        size = sum(p.stat().st_size for p in model_cache.rglob("*") if p.is_file() and not p.is_symlink())
        print(f"Model       : cached ({size / 1e9:.1f} GB on disk)")
    else:
        print("Model       : not cached; about 6.7 GB will download when the server starts")


# ── Upstream's edit to vLLM's DeepSeek-OCR processor ──────────────────────
PATCH = {"BASE_SIZE": "2048", "IMAGE_SIZE": "2048", "CROP_MODE": "False"}


def patch_vllm_processor() -> Path:
    """Set BASE_SIZE/IMAGE_SIZE to 2048 and CROP_MODE to False in the installed vLLM. Idempotent."""
    spec = importlib.util.find_spec("vllm")
    if spec is None:
        raise RuntimeError("vLLM is not installed in this kernel's environment; see README.md.")
    target = Path(spec.origin).parent / "transformers_utils" / "processors" / "deepseek_ocr.py"
    text = target.read_text()
    changed = []
    for name, value in PATCH.items():
        pattern = re.compile(rf"^{name}\s*=\s*(.+)$", re.M)
        match = pattern.search(text)
        if not match:
            raise RuntimeError(f"{name} not found in {target}; this vLLM version is not the one upstream patched.")
        if match.group(1).strip() != value:
            changed.append(f"{name}: {match.group(1).strip()} -> {value}")
            text = pattern.sub(f"{name} = {value}", text, count=1)
    if changed:
        target.write_text(text)
    print(f"Processor   : {target}")
    print("Changed     : " + (", ".join(changed) if changed else "nothing, already patched"))
    return target


# ── The server process ─────────────────────────────────────────────────────
class VLLMServer:
    """Start `vllm serve` in the background with upstream's flags, reuse it, and stop it."""

    def __init__(self, model_id: str, revision: str, served_name: str, host: str, port: int,
                 gpu_memory_utilization: float, max_model_len: int, log_path: Path, pid_path: Path,
                 max_num_seqs: int = 16):
        self.model_id, self.revision, self.served_name = model_id, revision, served_name
        self.host, self.port = host, port
        self.gpu_memory_utilization, self.max_model_len = gpu_memory_utilization, max_model_len
        self.log_path, self.pid_path = Path(log_path), Path(pid_path)
        self.max_num_seqs = max_num_seqs        # candidates decoded together in one batch
        self.base_url = f"http://{host}:{port}"

    def ready(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/health", timeout=2).status_code == 200
        except requests.RequestException:
            return False

    def log_tail(self, n: int = 15) -> str:
        if not self.log_path.exists():
            return ""
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])

    def client(self) -> OpenAI:
        return OpenAI(base_url=f"{self.base_url}/v1", api_key="EMPTY", timeout=6000)

    def _command(self, snapshot: str) -> list[str]:
        return [
            str(Path(sys.executable).parent / "vllm"), "serve", snapshot,
            "--served-model-name", self.served_name, "--trust-remote-code",
            "--no-enable-prefix-caching", "--mm-processor-cache-gb", "0",
            "--limit-mm-per-prompt", json.dumps({"image": 1}),
            "--max-model-len", str(self.max_model_len), "--max-num-seqs", str(self.max_num_seqs),
            "--gpu-memory-utilization", str(self.gpu_memory_utilization),
            "--compilation-config", json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY",
                                                "cudagraph_capture_sizes": self._capture_sizes()}),
            "--host", self.host, "--port", str(self.port),
        ]

    def _capture_sizes(self) -> list[int]:
        """CUDA-graph batch sizes: powers of two up to max_num_seqs, plus max_num_seqs itself."""
        sizes = [1 << i for i in range(self.max_num_seqs.bit_length()) if 1 << i <= self.max_num_seqs]
        return sorted(set(sizes + [self.max_num_seqs]))

    def start(self, timeout: float = 1800, stop_at_exit: bool = True, text_progress: bool = False) -> None:
        """Start the server (or reuse one already answering) and wait until it is ready.

        stop_at_exit=False leaves it running after this Python process ends (the CLI uses this).
        text_progress=True prints progress to the terminal instead of a notebook widget.
        """
        if self.ready():
            print(f"Reusing the vLLM server already running at {self.base_url}.")
            return
        snapshot = snapshot_download(self.model_id, revision=self.revision)
        cudnn_lib = Path(importlib.util.find_spec("nvidia.cudnn").submodule_search_locations[0]) / "lib"
        env = os.environ | {
            "LD_LIBRARY_PATH": f"{cudnn_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "TRITON_ALLOW_NON_CONSTEXPR_GLOBALS": "1",
        }
        log = open(self.log_path, "w")
        proc = subprocess.Popen(self._command(snapshot), stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)   # own process group: survives interrupts
        self.pid_path.write_text(str(proc.pid))
        if stop_at_exit:
            atexit.register(self.stop)

        status = widgets.HTML()
        if not text_progress:
            display(status)
        started = time.perf_counter()
        while not self.ready():
            if proc.poll() is not None:
                self.pid_path.unlink(missing_ok=True)
                raise RuntimeError(f"vLLM exited with code {proc.returncode}. Last log lines:\n{self.log_tail()}")
            elapsed = time.perf_counter() - started
            if elapsed > timeout:
                self.stop()
                raise TimeoutError(f"vLLM did not become ready in {timeout:.0f}s. Last log lines:\n{self.log_tail()}")
            last = (self.log_tail(1) or "starting…")[-110:]
            if text_progress:
                print(f"\r  starting vLLM · {elapsed:4.0f}s · {last:<110}", end="", flush=True)
            last = html.escape(last)
            status.value = (f'<span style="font-family:monospace">starting vLLM · {elapsed:.0f}s<br>'
                            f'<span style="color:#94a3b8">{last}</span></span>')
            time.sleep(1)
        ready_in = time.perf_counter() - started
        status.value = (f'<span style="font-family:monospace">✓ vLLM ready in '
                        f'{ready_in:.0f}s at {self.base_url}</span>')
        if text_progress:
            print(f"\r  ✓ vLLM ready in {ready_in:.0f}s at {self.base_url}" + " " * 100)

    def stop(self) -> None:
        """Stop the server this notebook started, including one left over from an earlier kernel."""
        if not self.pid_path.exists():
            print("No server PID file; nothing to stop.")
            return
        pid = int(self.pid_path.read_text())
        try:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(60):
                if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                    break
                time.sleep(0.5)
            else:
                os.killpg(pid, signal.SIGKILL)
            print(f"Stopped vLLM server (pid {pid}).")
        except ProcessLookupError:
            print("Server was not running.")
        self.pid_path.unlink(missing_ok=True)
