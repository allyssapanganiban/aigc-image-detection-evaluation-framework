from __future__ import annotations

from pathlib import Path
from typing import Iterable, List


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(root: str | Path, recursive: bool = True) -> List[Path]:
    root = Path(root)
    pattern = "**/*" if recursive else "*"
    return sorted([p for p in root.glob(pattern) if p.suffix.lower() in IMAGE_EXTS])


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_lines(path: str | Path, lines: Iterable[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

