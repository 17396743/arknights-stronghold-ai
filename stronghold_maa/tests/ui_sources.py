"""Read exactly the local assets referenced by the workbench, in page order."""
from pathlib import Path
import re


def workbench_sources(ui: Path) -> str:
    html = (ui / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r'(?:src|href)="/ui/([A-Za-z0-9_-]+\.(?:js|css))"', html)
    assert len(refs) == len(set(refs)), "工作台重复加载样式或脚本"
    assert "models.js" in refs and "console.js" in refs and "console.css" in refs
    return "\n".join([html, *((ui / name).read_text(encoding="utf-8") for name in refs)])
