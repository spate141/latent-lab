"""HTML rendering helpers for the notebook: data URIs, image panels, stat cards, memory panel."""
import base64
import html
import io

import psutil
from IPython.display import HTML, display
from PIL import Image

from .server import gpu_query


def svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def png_data_uri(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


CHECKER = ("background-color:#fff;background-image:linear-gradient(45deg,#eee 25%,transparent 25%),"
           "linear-gradient(-45deg,#eee 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#eee 75%),"
           "linear-gradient(-45deg,transparent 75%,#eee 75%);background-size:16px 16px;"
           "background-position:0 0,0 8px,8px -8px,-8px 0")


def img_tag(src: str, width: int, pixelated: bool = False) -> str:
    render = "image-rendering:pixelated;" if pixelated else ""
    return (f'<img src="{src}" style="width:{width}px;max-width:100%;{render}{CHECKER};'
            f'border:1px solid #334155;border-radius:8px">')


def panel(title: str, body: str, caption: str = "") -> str:
    cap = f'<div style="font-size:12px;color:#94a3b8;margin-top:6px">{caption}</div>' if caption else ""
    return (f'<div style="display:inline-block;vertical-align:top;margin:0 14px 10px 0">'
            f'<div style="font-weight:650;margin-bottom:6px">{title}</div>{body}{cap}</div>')


def stats_card(stats: dict) -> HTML:
    """Dark summary card for one vectorization."""
    cells = "".join(
        f'<div style="padding:8px 10px;background:#1e293b;border-radius:8px">'
        f'<div style="font-size:11px;color:#94a3b8;letter-spacing:.06em">{html.escape(k.upper())}</div>'
        f'<div style="font-size:18px;font-weight:700;font-family:monospace">{html.escape(str(v))}</div></div>'
        for k, v in stats.items()
    )
    return HTML(
        f'<div style="background:#0f172a;border:1px solid #334155;border-radius:12px;padding:16px;'
        f'max-width:820px;color:#e2e8f0;font-family:system-ui">'
        f'<div style="font-size:15px;font-weight:700;color:#fbbf24;margin-bottom:10px">✦ Vectorized</div>'
        f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px">{cells}</div></div>'
    )


def _bar(used: float, total: float, color: str, label: str) -> str:
    pct = min(used / total * 100, 100) if total > 0 else 0
    warn = " color:#ff6b6b;" if pct > 85 else ""
    return f"""
    <div style="margin:8px 0">
      <div style="display:flex; justify-content:space-between; font-size:13px;
                  font-family:monospace; margin-bottom:3px">
        <span style="font-weight:600">{label}</span>
        <span style="{warn}">{used:.2f} GB / {total:.2f} GB &nbsp;({pct:.1f}%)</span>
      </div>
      <div style="background:#2a2a2a; border-radius:6px; height:18px; overflow:hidden">
        <div style="width:{pct:.1f}%; height:100%; background:linear-gradient(90deg,{color});
                    border-radius:6px"></div>
      </div>
    </div>"""


def show_memory() -> None:
    """Render a VRAM and RAM usage panel."""
    rows = []
    gpu = gpu_query("name,memory.used,memory.total")
    if gpu:
        name, used, total = gpu
        rows.append(_bar(int(used) / 1024, int(total) / 1024, "#a855f7,#ec4899", f"VRAM used, all processes ({name})"))
    vm = psutil.virtual_memory()
    rows.append(_bar(psutil.Process().memory_info().rss / 1e9, vm.total / 1e9, "#10b981,#34d399", "RAM this process (RSS)"))
    rows.append(_bar((vm.total - vm.available) / 1e9, vm.total / 1e9, "#0ea5e9,#38bdf8", "RAM system total used"))
    display(HTML(f"""
    <div style="background:#1a1a2e; border:1px solid #333; border-radius:10px;
                padding:16px 20px; max-width:680px; color:#e2e8f0">
      <div style="font-size:15px; font-weight:700; margin-bottom:12px; color:#c084fc">⚡ Memory Usage</div>
      {''.join(rows)}
    </div>"""))
