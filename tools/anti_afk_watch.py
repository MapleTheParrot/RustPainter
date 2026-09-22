"""Keep Rust connected while RustPainter's GUI is closed.

The watcher fingerprints the calibrated Clear and Save controls while a paint
UI is open.  At each interval it focuses Rust, confirms those same controls
are still present, saves the sign, jumps, and reopens it with E.  If the paint
UI is absent or does not reopen, it logs the problem and sends no more input.
F7 or Escape stops it.

    python tools/anti_afk_watch.py --interval-minutes 15 --initial
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.input_controller import create_system_input_controller  # noqa: E402
from app.models import ScreenRect  # noqa: E402
from app.painter import PaintingTarget, _high_resolution_timer  # noqa: E402
from app.profiles import ProfileStore  # noqa: E402
from app.screen import (  # noqa: E402
    ForegroundRequirement,
    capture_region,
    find_window_matching,
    foreground_window_matches,
)
from app.ui_guard import PaintingUiGuard  # noqa: E402


VK_F7 = 0x76
VK_ESCAPE = 0x1B
RUST = ForegroundRequirement(title_contains="Rust", executable="RustClient.exe")


def _data_directory() -> Path:
    override = os.environ.get("RUST_PAINTER_DATA_DIR")
    if override:
        return Path(override).expanduser()
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "RustPainter" if local else Path.cwd() / "data"


def _stopped() -> bool:
    user32 = ctypes.windll.user32
    return bool(
        user32.GetAsyncKeyState(VK_F7) & 0x8000
        or user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000
    )


def _wait(seconds: float) -> bool:
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if _stopped():
            return False
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    return not _stopped()


def _focus_rust(timeout_seconds: float = 20.0) -> bool:
    window = find_window_matching(title_contains="Rust", executable="RustClient.exe")
    if window is None:
        return False
    user32 = ctypes.windll.user32
    user32.ShowWindow(window.hwnd, 9)
    user32.SetForegroundWindow(window.hwnd)
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline and not _stopped():
        if foreground_window_matches(RUST):
            return True
        time.sleep(0.25)
    return False


def _capture(rect: ScreenRect):
    return capture_region(rect)


def _break(controller, profile, guard: PaintingUiGuard) -> bool:
    if not _focus_rust():
        logging.warning("Rust could not be focused; anti-AFK input was skipped")
        return True
    verdict = guard.check(_capture)
    if not verdict.present:
        logging.warning(
            "The calibrated painting UI is not open (%s); anti-AFK input was skipped",
            verdict.describe(),
        )
        return True
    save = profile.save_button
    assert save is not None
    controller.click(
        save.left + save.width / 2,
        save.top + save.height / 2,
        hold_seconds=0.09,
    )
    if not _wait(0.5):
        return False
    controller.press_key("SPACE", hold_seconds=0.1)
    if not _wait(2.0):
        return False
    controller.press_key("E", hold_seconds=0.1)

    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and not _stopped():
        if _wait(0.5) and guard.check(_capture).present:
            logging.info("Anti-AFK break complete: saved, jumped, and reopened the sign")
            return True
    logging.error("The painting UI did not reopen; watcher stopped before more input")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="Profile name or id; defaults to the active profile")
    parser.add_argument("--interval-minutes", type=float, default=15.0)
    parser.add_argument("--initial", action="store_true", help="Run one break immediately")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()

    log_path = args.log or (_data_directory() / "logs" / "anti_afk_watch.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        handlers=(logging.FileHandler(log_path, encoding="utf-8"),),
        force=True,
    )

    store = ProfileStore(_data_directory() / "profiles")
    profile = store.require(args.profile) if args.profile else store.get_default()
    if profile is None:
        raise SystemExit("No calibration profile exists")
    if profile.save_button is None or profile.clear_button is None:
        raise SystemExit("The profile needs calibrated Save and Clear controls")
    target = PaintingTarget.from_profile(profile)
    guard = PaintingUiGuard.for_target(target)
    assert guard is not None
    if not _focus_rust():
        raise SystemExit("Rust could not be focused")
    guard.arm(_capture)
    # An immediate second look prevents a transient/blank capture from
    # becoming the long-lived UI fingerprint.
    if not _wait(0.5) or not guard.check(_capture).present:
        raise SystemExit("The calibrated painting UI is not stable on screen")

    interval = max(60.0, float(args.interval_minutes) * 60.0)
    controller = create_system_input_controller()
    logging.info(
        "Independent anti-AFK watcher started for %s (every %.1f minutes)",
        profile.name,
        interval / 60.0,
    )
    try:
        if args.initial and not _break(controller, profile, guard):
            return 1
        while _wait(interval):
            if not _break(controller, profile, guard):
                return 1
    finally:
        controller.release_all()
        logging.info("Independent anti-AFK watcher stopped")
    return 0


if __name__ == "__main__":
    with _high_resolution_timer():
        raise SystemExit(main())
