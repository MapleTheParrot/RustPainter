from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.models import ScreenRect
from app.ui_guard import (
    PaintingUiGuard,
    looks_like_hue_bar,
    region_signature,
    signature_similarity,
)


def rainbow(width: int, height: int, *, reverse: bool = False) -> Image.Image:
    """A vertical hue bar, fully saturated, like Rust's."""

    import colorsys

    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        hue = y / height
        if reverse:
            hue = 1.0 - hue
        pixels[y, :] = [int(c * 255) for c in colorsys.hsv_to_rgb(hue, 1.0, 1.0)]
    return Image.fromarray(pixels)


def button(width: int, height: int, text: str, fill=(88, 128, 40)) -> Image.Image:
    image = Image.new("RGB", (width, height), fill)
    ImageDraw.Draw(image).text((6, 4), text, fill=(230, 230, 230))
    return image


def world(width: int, height: int, seed: int = 7) -> Image.Image:
    """Something that is not the painting UI: a noisy game world."""

    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8))


class FakeScreen:
    """Captures the UI when it is open, and the world when it is not."""

    def __init__(self, target) -> None:
        self.target = target
        self.open = True
        self.captures = 0

    def __call__(self, rect) -> Image.Image:
        self.captures += 1
        size = (rect.width, rect.height)
        if not self.open:
            return world(*size, seed=self.captures)
        if rect == getattr(self.target, "save_button", None):
            return button(rect.width, rect.height, "SAVE")
        if rect == getattr(self.target, "clear_button", None):
            return button(rect.width, rect.height, "X", fill=(170, 50, 40))
        return Image.new("RGB", size, (21, 21, 12))


def _target(**extra):
    fields = {
        "canvas": ScreenRect(100, 100, 400, 80),
        "clear_button": ScreenRect(40, 40, 30, 30),
        "save_button": ScreenRect(600, 300, 100, 30),
    }
    fields.update(extra)
    return SimpleNamespace(**fields)


def test_the_real_hue_bar_is_recognised_any_way_up() -> None:
    """Setup detection anchors on the hue bar; it must read it as Rust draws it."""

    assert looks_like_hue_bar(rainbow(12, 100))
    assert looks_like_hue_bar(rainbow(12, 100, reverse=True))
    assert looks_like_hue_bar(rainbow(12, 100).transpose(Image.Transpose.ROTATE_90))
    # Dimmer, as behind a tint, and with a marker drawn across it.
    dim = Image.fromarray((np.asarray(rainbow(12, 100)) * 0.6).astype(np.uint8))
    assert looks_like_hue_bar(dim)
    marked = rainbow(12, 100)
    ImageDraw.Draw(marked).rectangle((0, 40, 11, 44), fill=(255, 255, 255))
    assert looks_like_hue_bar(marked)


def test_things_that_are_not_a_hue_bar_are_refused() -> None:
    assert not looks_like_hue_bar(Image.new("RGB", (12, 100), (21, 21, 12)))
    assert not looks_like_hue_bar(world(12, 100))
    # Saturated and colourful, but the hues are in no order.
    shuffled = np.asarray(rainbow(12, 100)).copy()
    np.random.default_rng(3).shuffle(shuffled, axis=0)
    assert not looks_like_hue_bar(Image.fromarray(shuffled))
    # A single saturated colour covers no spectrum.
    assert not looks_like_hue_bar(Image.new("RGB", (12, 100), (255, 0, 0)))


def test_a_widget_survives_a_highlight_but_not_its_absence() -> None:
    save = button(120, 30, "SAVE")
    reference = region_signature(save)
    brighter = Image.fromarray(
        np.clip(np.asarray(save, dtype=np.float32) * 1.3, 0, 255).astype(np.uint8)
    )
    assert signature_similarity(reference, region_signature(brighter)) > 0.95
    assert signature_similarity(reference, region_signature(world(120, 30))) < 0.3
    assert signature_similarity(reference, region_signature(Image.new("RGB", (120, 30)))) == 0.0


def test_a_flat_widget_falls_back_to_pixel_error() -> None:
    flat = region_signature(Image.new("RGB", (40, 20), (30, 30, 30)))
    assert signature_similarity(flat, flat) == pytest.approx(1.0)
    assert signature_similarity(flat, region_signature(Image.new("RGB", (40, 20), (230, 230, 230)))) < 0.3


def test_the_guard_watches_the_calibrated_buttons_and_skips_the_fields() -> None:
    """The Clear and Save buttons look the same all job; the Size and hex
    fields do not, because the painter types into them."""

    target = _target(
        brush_size_box=ScreenRect(800, 100, 40, 20),
        hex_color_box=ScreenRect(900, 100, 80, 24),
    )
    guard = PaintingUiGuard.for_target(target)
    assert guard is not None
    assert [region.name for region in guard.regions] == ["clear_button", "save_button"]
    only_save = PaintingUiGuard.for_target(_target(clear_button=None))
    assert only_save is not None
    assert [region.name for region in only_save.regions] == ["save_button"]
    assert PaintingUiGuard.for_target(SimpleNamespace()) is None


def test_the_ui_is_present_until_most_of_it_is_gone() -> None:
    """One widget under a tooltip or a highlight is still the UI; the lot of
    them vanishing together is the UI closed."""

    target = _target()
    screen = FakeScreen(target)
    guard = PaintingUiGuard.for_target(target)
    assert guard is not None
    with pytest.raises(RuntimeError):
        guard.check(screen)
    assert guard.arm(screen)
    assert guard.armed
    verdict = guard.check(screen)
    assert verdict.present and not verdict.missing, verdict.describe()

    original = screen.__call__

    def hide_save(rect):
        if rect == target.save_button:
            return world(rect.width, rect.height)
        return original(rect)

    verdict = guard.check(hide_save)
    assert verdict.present and verdict.missing == ("save_button",), verdict.describe()

    screen.open = False
    verdict = guard.check(screen)
    assert not verdict.present
    assert set(verdict.missing) == {"clear_button", "save_button"}
    guard.disarm()
    assert not guard.armed
