"""Repair a completed RustPainter run from Rust's texel-exact export.

This is the recovery path for a painting whose main artwork pass finished but
whose final verification failed.  It reconstructs the final color map from a
run report's ``plan.png``, starts at the end of that plan, downloads the sign
as it stands, and paints only required texels whose exported alpha is zero.
It never clears the sign and never replays the main artwork.

The process is independent of RustPainter's GUI.  Anti-AFK remains enabled
inside the painter, so closing the app does not stop it.  F7 or Escape aborts.

    python tools/repair_run.py --run 20260921-032502
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.input_controller import create_system_input_controller  # noqa: E402
from app.paint_plan import generate_paint_plan  # noqa: E402
from app.painter import Painter, PainterSettings, _high_resolution_timer  # noqa: E402
from app.profiles import ProfileStore  # noqa: E402
from app.screen import (  # noqa: E402
    ForegroundRequirement,
    find_window_matching,
    foreground_window_matches,
)


VK_F7 = 0x76
VK_ESCAPE = 0x1B
RUST = ForegroundRequirement(title_contains="Rust", executable="RustClient.exe")


def _data_directory() -> Path:
    override = os.environ.get("RUST_PAINTER_DATA_DIR")
    if override:
        return Path(override).expanduser()
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "RustPainter" if local else Path.cwd() / "data"


def _run_directory(value: str | None) -> Path:
    runs = _data_directory() / "runs"
    if value:
        candidate = Path(value).expanduser()
        if not candidate.is_dir():
            candidate = runs / value
        return candidate
    candidates = sorted(
        (path for path in runs.iterdir() if (path / "run.json").is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise SystemExit(f"No run reports were found in {runs}")
    return candidates[0]


def _focus_rust(timeout_seconds: float = 20.0) -> None:
    window = find_window_matching(title_contains="Rust", executable="RustClient.exe")
    if window is None:
        raise SystemExit("Rust is not running")
    user32 = ctypes.windll.user32
    user32.ShowWindow(window.hwnd, 9)
    user32.SetForegroundWindow(window.hwnd)
    deadline = time.monotonic() + timeout_seconds
    while not foreground_window_matches(RUST):
        if time.monotonic() >= deadline:
            raise SystemExit("Rust could not be brought to the foreground")
        time.sleep(0.25)


def _panic_watch(painter: Painter, stop: threading.Event) -> None:
    user32 = ctypes.windll.user32
    while not stop.wait(0.02):
        if (
            user32.GetAsyncKeyState(VK_F7) & 0x8000
            or user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000
        ):
            painter.abort("panic key")
            return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        help="Run-report folder or its timestamp; defaults to the newest report",
    )
    parser.add_argument("--countdown", type=float, default=3.0)
    parser.add_argument("--timeout", type=float, default=2 * 3600.0)
    parser.add_argument("--anti-afk-minutes", type=float, default=15.0)
    args = parser.parse_args()

    run = _run_directory(args.run)
    report_path = run / "run.json"
    plan_path = run / "plan.png"
    if not report_path.is_file() or not plan_path.is_file():
        raise SystemExit(f"{run} is not a complete run report")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    profile_id = str(report.get("profile", {}).get("id") or "")
    if not profile_id:
        raise SystemExit("The run report does not identify its calibration profile")
    profile = ProfileStore(_data_directory() / "profiles").require(profile_id)
    if profile.download_button is None:
        raise SystemExit("The profile needs its Download button calibrated")
    if profile.save_button is None:
        raise SystemExit("The profile needs its Save button calibrated for anti-AFK")

    plan = generate_paint_plan(Image.open(plan_path).convert("RGBA"))
    expected_size = (
        int(report.get("settings", {}).get("image", {}).get("logical_width", 0)),
        int(report.get("settings", {}).get("image", {}).get("logical_height", 0)),
    )
    if expected_size != (plan.width, plan.height):
        raise SystemExit(
            f"The run expected a {expected_size[0]}x{expected_size[1]} plan, "
            f"but {plan_path} is {plan.width}x{plan.height}"
        )

    settings = replace(
        PainterSettings.from_mapping(report["settings"]),
        countdown_seconds=max(0.0, float(args.countdown)),
        require_foreground=True,
        verify_passes=max(3, int(report["settings"]["painting"].get("verify_passes", 3))),
        confirm_strokes=False,
        anti_afk_enabled=True,
        anti_afk_interval_seconds=max(60.0, float(args.anti_afk_minutes) * 60.0),
        ui_guard_enabled=True,
    )

    log_path = run / "repair.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=(
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ),
        force=True,
    )
    logging.info(
        "Repairing %s from the end of its %d-stroke plan; the sign will not be cleared",
        run.name,
        plan.stroke_count,
    )

    _focus_rust()
    controller = create_system_input_controller()
    painter = Painter(controller)
    painter.keep_exports_in(run / "repair-exports")
    stop = threading.Event()
    threading.Thread(target=_panic_watch, args=(painter, stop), daemon=True).start()
    started = time.monotonic()
    try:
        if not painter.start(
            plan,
            profile,
            settings,
            start_stroke=plan.stroke_count,
        ):
            raise SystemExit("The repair did not start")
        while painter.is_alive and time.monotonic() - started < args.timeout:
            time.sleep(0.5)
        if painter.is_alive:
            painter.abort("repair timeout")
        painter.wait(30.0)
    finally:
        stop.set()
        controller.release_all()

    elapsed = time.monotonic() - started
    logging.info(
        "Repair finished: %s (%s), %.0f seconds",
        painter.state.value,
        painter.state_reason,
        elapsed,
    )
    return 0 if painter.state.value == "completed" else 1


if __name__ == "__main__":
    with _high_resolution_timer():
        raise SystemExit(main())
