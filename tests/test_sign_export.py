from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from app.sign_export import ExportWatcher, load_export


def _write_export(directory: Path, stamp: int, painted: bool = True) -> Path:
    image = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    if painted:
        image.putpixel((2, 1), (30, 60, 220, 255))
    path = directory / f"artists_canvas_XXL_500x250_{stamp}.png"
    image.save(path)
    return path


def _write_renamed_export(directory: Path, name: str) -> Path:
    image = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    image.putpixel((2, 1), (30, 60, 220, 255))
    path = directory / name
    image.save(path)
    return path


def test_load_export_reads_texels_and_whether_they_were_painted(tmp_path: Path) -> None:
    path = _write_export(tmp_path, 1)
    export = load_export(path)
    assert (export.columns, export.rows) == (8, 4)
    assert export.painted.sum() == 1 and export.painted[1, 2]
    assert tuple(export.rgb[1, 2]) == (30.0, 60.0, 220.0)


def test_the_watcher_takes_only_the_file_that_appeared_after_its_click(tmp_path: Path) -> None:
    """The user's own downloads are never read or removed; the painter's is."""

    old = _write_export(tmp_path, 100)
    os.utime(old, (time.time() - 3600, time.time() - 3600))
    watcher = ExportWatcher(tmp_path)
    watcher.snapshot()
    produced = _write_export(tmp_path, 200)
    export = watcher.collect(wait_seconds=2.0, sleep=lambda s: None)
    assert export is not None and export.painted[1, 2]
    assert not produced.exists(), "the painter's own export is cleaned off the desktop"
    assert old.exists(), "a file that was there before the click is left alone"


def test_the_watcher_accepts_a_new_png_when_rust_changes_the_export_name(
    tmp_path: Path,
) -> None:
    """Filename changes must not leave every audit download on the Desktop."""

    user_picture = _write_renamed_export(tmp_path, "my-painting.png")
    watcher = ExportWatcher(tmp_path)
    watcher.snapshot()
    produced = _write_renamed_export(tmp_path, "sign-export-new-format.png")

    export = watcher.collect(wait_seconds=2.0, sleep=lambda s: None)

    assert export is not None and export.painted[1, 2]
    assert not produced.exists(), "the PNG created by the painter's click is removed"
    assert user_picture.exists(), "a pre-existing PNG is never consumed or removed"


def test_the_watcher_gives_up_quietly_when_nothing_appears(tmp_path: Path) -> None:
    watcher = ExportWatcher(tmp_path)
    watcher.snapshot()
    assert watcher.collect(wait_seconds=0.3, sleep=lambda s: time.sleep(min(s, 0.05))) is None


def test_the_watcher_can_keep_the_export_in_a_run_folder(tmp_path: Path) -> None:
    watcher = ExportWatcher(tmp_path)
    watcher.snapshot()
    _write_export(tmp_path, 300)
    export = watcher.collect(wait_seconds=2.0, sleep=lambda s: None, keep_copy_in=tmp_path / "run")
    assert export is not None
    assert Path(export.source).parent == tmp_path / "run"
    assert not list(tmp_path.glob("artists_canvas_*.png"))


def test_an_export_window_reads_the_visible_texels_one_to_one() -> None:
    import numpy as np
    import pytest

    from app.sign_export import SignExport

    rgb = np.zeros((512, 1024, 3), dtype=np.float32)
    painted = np.zeros((512, 1024), dtype=bool)
    rgb[12, 10] = (1.0, 2.0, 3.0)
    painted[12, 10] = True
    export = SignExport(rgb=rgb, painted=painted, source="x")
    window = export.window(10, 12, 1000, 489)
    assert (window.columns, window.rows) == (1000, 489)
    assert window.painted[0, 0] and window.painted.sum() == 1
    assert tuple(window.rgb[0, 0]) == (1.0, 2.0, 3.0)
    with pytest.raises(ValueError):
        export.window(30, 12, 1000, 489)
