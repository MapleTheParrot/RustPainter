"""A paint job on a sign with a real texel grid lands every cell on its texel."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from PIL import Image

from app.input_controller import InputEvent, MockInputController
from app.models import ColorGroup, PaintPlan, ScreenRect, Stroke
from app.cursor_map import SweepError
from app.painter import (
    Painter,
    PainterSettings,
    PainterState,
    PaintingTarget,
    _Job,
    _only_isolated_corner_misses,
)
from app.profiles import CalibrationProfile
from app.sign_export import SignExport
from test_texel_grid import SimulatedSign


def _profile() -> CalibrationProfile:
    return CalibrationProfile.new(
        "Texel sign",
        canvas=ScreenRect(100, 100, 640, 320),
        hex_color_box=ScreenRect(1200, 60, 80, 24),
        brush_size_box=ScreenRect(800, 100, 60, 24),
        clear_button=ScreenRect(880, 100, 24, 24),
        circle_brush_button=ScreenRect(920, 100, 20, 20),
        square_brush_button=ScreenRect(950, 100, 20, 20),
    )


def _settings(**overrides: object) -> PainterSettings:
    values: dict[str, object] = {
        "countdown_seconds": 0.0,
        "mouse_down_duration_seconds": 0.0,
        "delay_after_hue_seconds": 0.0,
        "delay_after_saturation_value_seconds": 0.0,
        "delay_between_strokes_seconds": 0.0,
        "delay_between_colors_seconds": 0.0,
        "stroke_speed_pixels_per_second": 20_000.0,
        "stroke_interpolation_step_pixels": 4.0,
        "progress_callback_interval_seconds": 0.0,
        "safety_poll_interval_seconds": 0.002,
        "apply_brush_size": True,
        "verify_passes": 0,
        # Checking each color as it goes down captures the screen; the tests
        # that exercise it turn it on against a simulated sign.
        "confirm_strokes": False,
    }
    values.update(overrides)
    return PainterSettings(**values)  # type: ignore[arg-type]


class ReplayingTexelSign(SimulatedSign):
    """A texel sign driven by replaying everything the painter did.

    Size numbers typed into the field set the stamp's width in texels, a click
    on the clear control wipes the texture, a click in the hue bar starts a new
    color, and while the button is held every move paints the texels along
    its path - which is what the game does, and what turns a run of cells
    into a line.  With ``shift_lines`` the sign also has the game's line
    tool: while Shift is held the drag's path is not painted, and the
    release fills a straight run of texels from the press to the release,
    the way Rust draws it.  A cursor jump wider than ``max_drag_step_px``
    while pressed paints only where the cursor arrives, as the game does
    when it never samples the positions in between.
    """

    PALETTE = ((200, 30, 160), (30, 200, 60), (40, 90, 230), (240, 180, 20), (20, 20, 20))

    def __init__(
        self,
        controller: MockInputController,
        profile: CalibrationProfile,
        *,
        shift_lines: bool = False,
        min_dab_hold: float = 0.0,
        max_drag_step_px: float = 8.0,
        dead_columns: frozenset[int] = frozenset(),
        faithful_colors: bool = False,
        min_gap_seconds: float = 0.0,
        max_drag_texels_per_second: float = float("inf"),
        crossing_drags: bool = False,
        line_tool_badge: ScreenRect | None = None,
        texture_margin: tuple[int, int, int, int] = (0, 0, 0, 0),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.controller = controller
        self.profile = profile
        # Texels of the texture the frame hides on the left, top, right and
        # bottom: never shown, never paintable, but in every export (the
        # ornate XXL hides ten to twelve on each side of its 1024x512).
        self.texture_margin = texture_margin
        # The game's "LINE TOOL ACTIVE" badge: drawn over this screen box
        # in every capture taken while Shift is held, and a press or release
        # made inside it goes to the badge, not the sign.
        self.line_tool_badge = line_tool_badge
        # Drags paint the texel centres their segment crosses (the game's
        # measured behaviour), whatever the jump; the release is excluded.
        self.crossing_drags = crossing_drags
        self.canvas = profile.canvas
        self.base = self.texture.copy()
        self.shift_lines = shift_lines
        self.shift_lines_drawn = 0
        self.max_drag_step_px = max_drag_step_px
        # Columns where a stamp narrower than Size 1.5 never takes: a sign
        # whose smallest brush is smaller than a texel, seen through the
        # cursor quantization that decides which texels it can reach.
        self.dead_columns = dead_columns
        # Paint the colour the painter asked for (a "select_color" marker the
        # test records after each pick) instead of cycling the palette on hue
        # clicks, so a verification pass can compare the sign with the plan.
        self.faithful_colors = faithful_colors
        # A press that begins sooner than this after the previous release is
        # merged into it by the game and paints nothing (needs event times).
        self.min_gap_seconds = min_gap_seconds
        # A drag commanded faster than this (a "drag_rate" marker the test
        # records before each stroke) paints only where its cursor events
        # arrive, not the path between - the game sampling too rarely.
        self.max_drag_texels_per_second = max_drag_texels_per_second
        # (y0, y1, dy): presses whose cursor y lies in [y0, y1) land as if
        # the cursor were dy pixels lower - a local error in the game's
        # cursor map that only a re-aim can correct.  None for a true map.
        self.cursor_band: tuple[float, float, float] | None = None
        # A press-and-release quicker than this paints nothing, like a game
        # frame that never sampled the button down.  Needs a controller that
        # records event times (TimedMockController); zero keeps every dab.
        self.min_dab_hold = min_dab_hold
        self.painted: dict[tuple[int, int], tuple[int, int, int]] = {}

    def _on_texture(self, x: float, y: float) -> bool:
        """The game takes paint clicks on the texture, not on a rectangle."""

        ox, oy = self.origin
        return (
            ox <= x < ox + self.columns * self.pitch[0]
            and oy <= y < oy + self.rows * self.pitch[1]
        )

    def _texel_at(self, x: float, y: float) -> tuple[int, int]:
        ox, oy = self.origin
        px, py = self.pitch
        if self.cursor_band is not None and self.cursor_band[0] <= y < self.cursor_band[1]:
            y = y + self.cursor_band[2]
        return (
            math.floor((x - ox - self.cursor_shift[0]) / px) + self.stamp_offset[0],
            math.floor((y - oy - self.cursor_shift[1]) / py) + self.stamp_offset[1],
        )

    def _stamp_texel(self, column: int, row: int, size: float, color) -> None:
        if size < 1.5 and column in self.dead_columns:
            return
        reach = int(max(1.0, size) // 2)
        for r in range(row - reach, row + reach + 1):
            for c in range(column - reach, column + reach + 1):
                if 0 <= c < self.columns and 0 <= r < self.rows:
                    self.texture[r, c] = color
                    self.painted[(c, r)] = color

    def _stamp(self, x: float, y: float, size: float, color) -> None:
        column, row = self._texel_at(x, y)
        self._stamp_texel(column, row, size, color)

    def _stamp_crossed(self, start, end, size: float, color) -> None:
        """Paint the texels whose centres the open segment [start, end) crosses."""

        ox, oy = self.origin
        px, py = self.pitch
        u0 = (start[0] - ox - self.cursor_shift[0]) / px
        u1 = (end[0] - ox - self.cursor_shift[0]) / px
        v0 = (start[1] - oy - self.cursor_shift[1]) / py
        v1 = (end[1] - oy - self.cursor_shift[1]) / py
        steps = max(1, int(math.ceil(max(abs(u1 - u0), abs(v1 - v0)) * 8)))
        seen: set[tuple[int, int]] = set()
        for step in range(steps):
            t = step / steps  # never t == 1: the release point is not crossed
            u = u0 + (u1 - u0) * t
            v = v0 + (v1 - v0) * t
            u_next = u0 + (u1 - u0) * (step + 1) / steps
            v_next = v0 + (v1 - v0) * (step + 1) / steps
            for k in range(int(math.floor(min(u, u_next))), int(math.floor(max(u, u_next))) + 1):
                centre = k + 0.5
                if min(u, u_next) < centre <= max(u, u_next) and abs(v - (math.floor(v) + 0.5)) <= 0.5:
                    texel = (k + self.stamp_offset[0], int(math.floor(v)) + self.stamp_offset[1])
                    if texel not in seen and self._on_texture(ox + (k + 0.5) * px, start[1]):
                        seen.add(texel)
                        self._stamp_texel(texel[0], texel[1], size, color)
            for m in range(int(math.floor(min(v, v_next))), int(math.floor(max(v, v_next))) + 1):
                centre = m + 0.5
                if min(v, v_next) < centre <= max(v, v_next) and abs(u1 - u0) < 1e-9:
                    texel = (int(math.floor(u)) + self.stamp_offset[0], m + self.stamp_offset[1])
                    if texel not in seen and self._on_texture(start[0], oy + (m + 0.5) * py):
                        seen.add(texel)
                        self._stamp_texel(texel[0], texel[1], size, color)

    def _replay(self) -> None:
        self.texture = self.base.copy()
        self.painted = {}
        self.shift_lines_drawn = 0
        size = 1.0
        digits = ""
        position = (0, 0)
        down = False
        shift_down = False
        anchor: tuple[int, int] | None = None
        color_index = -1
        color = self.PALETTE[0]
        times = getattr(self.controller, "event_times", None)
        # (column, row, size, color, event index of the press) of a press
        # whose fate depends on how long it stays down.
        pending: tuple[int, int, float, tuple[int, int, int], int] | None = None

        def flush_pending() -> None:
            nonlocal pending
            if pending is not None:
                self._stamp_texel(pending[0], pending[1], pending[2], pending[3])
                pending = None

        line_from: tuple[int, int] | None = None
        last_up_time: float | None = None
        pending_rate: float | None = None
        drag_rate: float | None = None
        unsampled_travel = 0.0
        for index, event in enumerate(self.controller.events):
            if event.kind == "move" and event.x is not None and event.y is not None:
                new_position = (event.x, event.y)
                if down and self._on_texture(*position):
                    # The cursor moved while pressed: this is a drag, whose
                    # press paints however short it was.
                    flush_pending()
                    if self.shift_lines and shift_down and line_from is not None:
                        pass  # the line tool paints nothing until the release
                    else:
                        travel = math.hypot(new_position[0] - position[0], new_position[1] - position[1])
                        too_fast = drag_rate is not None and drag_rate > self.max_drag_texels_per_second
                        if too_fast:
                            # Sampled too rarely: the game sees one position
                            # in several and paints only there.
                            unsampled_travel += travel
                            if unsampled_travel >= 12.0:
                                unsampled_travel = 0.0
                                if self._on_texture(*new_position):
                                    self._stamp(new_position[0], new_position[1], size, color)
                        elif self.crossing_drags:
                            # What the game was measured to do with a drag,
                            # however far it jumps: paint every texel whose
                            # centre the segment crosses, the release point
                            # itself excluded (so a drag released on the
                            # first pixel of its last texel leaves it bare).
                            self._stamp_crossed(position, new_position, size, color)
                        elif travel > self.max_drag_step_px:
                            # Too far for one frame: the game never saw the
                            # positions between, only where the cursor arrived.
                            if self._on_texture(*new_position):
                                self._stamp(new_position[0], new_position[1], size, color)
                        else:
                            steps = max(1, int(travel))
                            for step in range(1, steps + 1):
                                t = step / steps
                                self._stamp(
                                    position[0] + (new_position[0] - position[0]) * t,
                                    position[1] + (new_position[1] - position[1]) * t,
                                    size,
                                    color,
                                )
                position = new_position
            elif event.kind == "key_down":
                value = event.value
                if value == "SHIFT":
                    shift_down = True
                    digits = ""
                elif value == 0xBE:
                    digits += "."
                elif isinstance(value, str) and len(value) == 1 and value.isdigit():
                    digits += value
                elif value == "ENTER":
                    size = float(digits) if digits else size
                    digits = ""
                else:
                    digits = ""
            elif event.kind == "key_up":
                if event.value == "SHIFT":
                    shift_down = False
            elif event.kind == "select_color":
                color = tuple(int(v) for v in event.value)  # type: ignore[union-attr]
            elif event.kind == "drag_rate":
                pending_rate = None if event.value is None else float(event.value)  # type: ignore[arg-type]
            elif event.kind == "mouse_down":
                down = True
                drag_rate, pending_rate = pending_rate, None
                if (
                    self.min_gap_seconds > 0.0
                    and times is not None
                    and index < len(times)
                    and last_up_time is not None
                    and times[index] - last_up_time < self.min_gap_seconds
                    and self._on_texture(*position)
                ):
                    # Too soon after the last release: the game never saw the
                    # button come up, so this press is part of the previous one.
                    down = False
                    continue
                if self.profile.clear_button.contains(*position):
                    self.texture = self.base.copy()
                    self.painted = {}
                    anchor = None
                elif self.profile.hex_color_box.contains(*position):
                    if not self.faithful_colors:
                        color_index += 1
                        color = self.PALETTE[color_index % len(self.PALETTE)]
                elif self._under_badge(position, shift_down):
                    # The badge took the press; nothing reaches the sign.
                    down = False
                elif self._on_texture(*position):
                    landed = self._texel_at(position[0], position[1])
                    if self.shift_lines and shift_down:
                        # The line tool: the press marks one end and paints
                        # it; the release will fill the straight run.
                        self._stamp(position[0], position[1], size, color)
                        line_from = landed
                    elif (
                        self.min_dab_hold > 0.0
                        and times is not None
                        and index < len(times)
                    ):
                        # Held long enough it paints on release; see mouse_up.
                        pending = (landed[0], landed[1], size, color, index)
                    else:
                        self._stamp(position[0], position[1], size, color)
                    anchor = landed
            elif event.kind == "mouse_up":
                if down and times is not None and index < len(times):
                    last_up_time = times[index]
                down = False
                if line_from is not None:
                    if self._under_badge(position, shift_down):
                        pass  # the badge took the release: no line is drawn
                    elif self.shift_lines and shift_down and self._on_texture(*position):
                        # The game draws the straight run itself, texel to
                        # texel from the press to the release, however far
                        # the cursor jumped.
                        landed = self._texel_at(position[0], position[1])
                        steps = max(abs(landed[0] - line_from[0]), abs(landed[1] - line_from[1]), 1)
                        for step in range(steps + 1):
                            t = step / steps
                            self._stamp_texel(
                                round(line_from[0] + (landed[0] - line_from[0]) * t),
                                round(line_from[1] + (landed[1] - line_from[1]) * t),
                                size,
                                color,
                            )
                        self.shift_lines_drawn += 1
                    line_from = None
                if pending is not None:
                    held = (
                        times[index] - times[pending[4]]
                        if times is not None and index < len(times)
                        else self.min_dab_hold
                    )
                    if held >= self.min_dab_hold:
                        flush_pending()
                    else:
                        pending = None

    def export(self):
        """The sign's texture as Rust's download would write it."""

        import numpy as np

        from app.sign_export import SignExport

        self._replay()
        rgb = np.asarray(self.texture, dtype=np.float32).copy()
        painted = np.zeros((self.rows, self.columns), dtype=bool)
        for (c, r) in self.painted:
            painted[r, c] = True
        left, top, right, bottom = self.texture_margin
        if any(self.texture_margin):
            rgb = np.pad(rgb, ((top, bottom), (left, right), (0, 0)))
            painted = np.pad(painted, ((top, bottom), (left, right)))
        return SignExport(rgb=rgb, painted=painted, source="simulated")

    def _under_badge(self, position: tuple[int, int], shift_down: bool) -> bool:
        badge = self.line_tool_badge
        return badge is not None and shift_down and badge.contains(*position)

    def capture(self, rect) -> Image.Image:
        canvas = self.canvas
        margin_rect = (
            rect.left < canvas.left
            and rect.top < canvas.top
            and rect.left + rect.width > canvas.left + canvas.width
        )
        if (rect.left, rect.top) != (canvas.left, canvas.top) and not margin_rect:
            return Image.new("RGB", (rect.width, rect.height), (21, 21, 12))
        self._replay()
        image = super().capture(rect)
        badge = self.line_tool_badge
        if badge is not None and "SHIFT" in self.controller.held_keys:
            # A dark pill with pale lettering, wherever it overlaps the capture.
            left = max(0, badge.left - rect.left)
            top = max(0, badge.top - rect.top)
            right = min(rect.width, badge.right - rect.left)
            bottom = min(rect.height, badge.bottom - rect.top)
            if right > left and bottom > top:
                pixels = np.asarray(image).copy()
                pixels[top:bottom, left:right] = (52, 52, 52)
                pixels[top + 4 : bottom - 4 : 3, left + 6 : right - 6] = (230, 230, 230)
                image = Image.fromarray(pixels, "RGB")
        return image


def _impatient(painter: Painter) -> Painter:
    painter._CAPTURE_SETTLE_SECONDS = 0.0  # type: ignore[misc]
    painter._CONFIRM_SETTLE_SECONDS = 0.0  # type: ignore[misc]
    painter._CLEAR_SETTLE_SECONDS = 0.0  # type: ignore[misc]
    painter._KEY_HOLD_SECONDS = 0.0  # type: ignore[misc]
    painter._KEY_GAP_SECONDS = 0.0  # type: ignore[misc]
    painter._SETTLE_FLOOR_SECONDS = 0.0  # type: ignore[misc]
    painter._STROKE_GAP_FLOOR_SECONDS = 0.0  # type: ignore[misc]
    painter._LONG_DRAG_MAX_TEXELS_PER_SECOND = float("inf")  # type: ignore[misc]
    painter._LONG_DRAG_MAX_STEP_TEXELS = float("inf")  # type: ignore[misc]
    return painter


def test_a_paint_job_lands_every_cell_on_its_texel() -> None:
    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    # 128x64 texels on a quad a little larger than, and offset from, the
    # hand-dragged rectangle, with the cursor mapping sitting off the lattice.
    # (A stamp that lands a whole texel from the cursor's is covered by the
    # grid tests; here it would put the far column outside the quad, where
    # the painter rightly never sends the mouse.)
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    # A native-resolution plan: a run, a lone dot, and both far corners.
    plan = PaintPlan(
        128,
        64,
        (
            ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(0, 0, 0, 0)), 1),
            ColorGroup((200, 40, 40), (Stroke(64, 40, 64, 40), Stroke(127, 63, 127, 63)), 1),
        ),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason

    grid = painter.measured_texel_grid
    assert grid is not None
    assert (grid.columns, grid.rows) == (128, 64)
    assert abs(grid.pitch_x - 5.02) < 0.003
    assert abs(grid.origin_x - 99.4) < 0.3

    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, 10) for x in range(10, 31)} | {(0, 0), (64, 40), (127, 63)}
    assert set(sign.painted) == expected
    assert not controller.held_buttons


def _frameless(painter: Painter) -> Painter:
    """Strip only the waits that exist for a real sign to redraw.

    Unlike :func:`_impatient` this keeps the timing floors and the long-drag
    cap, which are what the test below is about.
    """

    painter._CAPTURE_SETTLE_SECONDS = 0.0  # type: ignore[misc]
    painter._CONFIRM_SETTLE_SECONDS = 0.0  # type: ignore[misc]
    painter._CLEAR_SETTLE_SECONDS = 0.0  # type: ignore[misc]
    painter._KEY_HOLD_SECONDS = 0.0  # type: ignore[misc]
    painter._KEY_GAP_SECONDS = 0.0  # type: ignore[misc]
    return painter


def test_a_long_drag_at_top_speed_paints_exactly_its_run_on_the_measured_grid() -> None:
    """Turbo as typed - 2200 px/s, an 8 px step, zero delays - on a measured
    sign: the drag is brought down to the texel rate with an event on every
    texel, and paints its cells and nothing past either end."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _frameless(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128,
        64,
        (ColorGroup((40, 80, 160), (Stroke(4, 30, 123, 30),), 1),),
    )
    turbo = _settings(
        stroke_speed_pixels_per_second=2200.0,
        stroke_interpolation_step_pixels=8.0,
        mouse_down_duration_seconds=0.012,
    )

    assert painter.start(plan, profile, turbo)
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None and (grid.columns, grid.rows) == (128, 64)

    sign.capture(profile.canvas)  # replay to the end of the job
    assert set(sign.painted) == {(x, 30) for x in range(4, 124)}

    # The artwork stroke is the last press on the texture: find its moves.
    presses: list[list[tuple[int, int]]] = []
    down = False
    for event in controller.events:
        if event.kind == "mouse_down":
            down = True
            presses.append([])
        elif event.kind == "mouse_up":
            down = False
        elif down and event.kind == "move" and event.x is not None:
            presses[-1].append((event.x, event.y))
    moves = [m for m in presses if len(m) > 50][-1]
    assert all(abs(b[0] - a[0]) <= math.ceil(grid.pitch_x) for a, b in zip(moves, moves[1:]))
    assert len(moves) >= 119


def _wide_profile() -> CalibrationProfile:
    return CalibrationProfile.new(
        "Non-canonical sign",
        canvas=ScreenRect(100, 100, 900, 450),
        hex_color_box=ScreenRect(1200, 60, 80, 24),
        brush_size_box=ScreenRect(1300, 100, 60, 24),
        clear_button=ScreenRect(1380, 100, 24, 24),
        circle_brush_button=ScreenRect(1420, 100, 20, 20),
        square_brush_button=ScreenRect(1450, 100, 20, 20),
    )


def _paint_non_canonical_sign(measure_texel_grid: bool) -> tuple[set[tuple[int, int]], set[tuple[int, int]], Painter]:
    """Paint a dotted cross on a 300x150 sign, a size no table lists."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _wide_profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=300,
        rows=150,
        origin=(99.2, 100.9),
        pitch=(3.004, 2.998),
        cursor_shift=(0.9, -0.4),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        300,
        150,
        (
            ColorGroup((40, 80, 160), tuple(Stroke(x, 75, x, 75) for x in range(0, 300, 7)), 1),
            ColorGroup((200, 40, 40), tuple(Stroke(150, y, 150, y) for y in range(0, 150, 5)), 1),
        ),
    )
    assert painter.start(plan, profile, _settings(measure_texel_grid=measure_texel_grid))
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    sign.capture(profile.canvas)
    expected = {(x, 75) for x in range(0, 300, 7)} | {(150, y) for y in range(0, 150, 5)}
    return set(sign.painted), expected, painter


def test_a_sign_of_no_canonical_size_is_painted_exactly_only_with_the_grid() -> None:
    """The brush-derived count snaps 300 to 320; the measured grid does not.

    Both runs paint the same plan on the same sign.  With the grid measured
    every cell lands on its texel; without it the inferred 320-column grid
    stretches the strokes across the 300-column texture and most of them
    land a texel or more off.  The second half is not a behaviour to keep,
    it is the reason the first half exists.
    """

    painted, expected, painter = _paint_non_canonical_sign(True)
    grid = painter.measured_texel_grid
    assert grid is not None and (grid.columns, grid.rows) == (300, 150)
    assert painted == expected

    painted, expected, painter = _paint_non_canonical_sign(False)
    assert painter.measured_texel_grid is None
    assert len(painted & expected) < len(expected) // 2


def _measure_grid_on(sign_kwargs: dict) -> dict:
    """Run one sizing-on job so a profile can carry the grid it measured."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(controller, profile, **sign_kwargs)
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128, 64, (ColorGroup((40, 80, 160), (Stroke(0, 0, 0, 0),), 1),)
    )
    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None
    return grid.to_dict()


def test_with_sizing_off_a_job_paints_on_the_grid_the_profile_stores() -> None:
    """Automatic sizing off means nothing is typed into the Size field and no
    probe is stamped - but the job still aims by the grid an earlier job
    measured, not by the hand-dragged rectangle, whose half-texel error
    leaves rows bare at native resolution."""

    sign_kwargs = dict(
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    stored = _measure_grid_on(sign_kwargs)

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    profile.metadata["texel_grid"] = stored
    sign = ReplayingTexelSign(controller, profile, **sign_kwargs)
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128,
        64,
        (
            ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(0, 0, 0, 0)), 1),
            ColorGroup((200, 40, 40), (Stroke(64, 40, 64, 40), Stroke(127, 63, 127, 63)), 1),
        ),
    )

    assert painter.start(plan, profile, _settings(apply_brush_size=False))
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason

    # Adopted, not measured: the Size field and clear control were never touched.
    assert painter.measured_texel_grid is not None
    assert painter.measured_texel_grid.to_dict() == stored
    # Only the hex digits of the colors; nothing was committed into the Size
    # field, which is cleared and ended with Enter.
    assert not any(
        event.kind == "key_down" and event.value in {"BACKSPACE", "DELETE", "ENTER"}
        for event in controller.events
    )
    positions = []
    position = (0, 0)
    for event in controller.events:
        if event.kind == "move" and event.x is not None and event.y is not None:
            position = (event.x, event.y)
        elif event.kind == "mouse_down":
            positions.append(position)
    assert profile.clear_button is not None
    assert not any(profile.clear_button.contains(*p) for p in positions)

    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, 10) for x in range(10, 31)} | {(0, 0), (64, 40), (127, 63)}
    assert set(sign.painted) == expected
    assert not controller.held_buttons


def test_a_stored_grid_off_the_rectangle_is_not_painted_on() -> None:
    """A grid measured with the sign framed elsewhere is stale: the rectangle
    re-dragged around the new framing no longer holds it, and the job falls
    back to the rectangle rather than aim at where the sign used to be."""

    from app.texel_grid import TexelGridModel

    controller = MockInputController()
    profile = _profile()
    assert profile.canvas is not None
    stale = TexelGridModel(
        columns=128,
        rows=64,
        pitch_x=5.0,
        pitch_y=5.0,
        origin_x=profile.canvas.left + 0.2 * profile.canvas.width,
        origin_y=profile.canvas.top,
    )
    profile.metadata["texel_grid"] = stale.to_dict()
    painter = Painter(controller)
    plan = PaintPlan(128, 64, (ColorGroup((40, 80, 160), (Stroke(0, 0, 0, 0),), 1),))
    painter.configure(plan, profile, _settings(apply_brush_size=False))
    job = painter._job
    assert job is not None
    assert job.target.texel_grid is not None
    painter._adopt_stored_texel_grid(job)
    assert job.texel_grid is None
    assert painter.measured_texel_grid is None


def test_long_straight_runs_go_down_as_shift_lines_when_the_probe_proves_them() -> None:
    """On a sign with the line mechanic, the probe proves it and long rows
    become a press, a jump and a release with Shift held; short runs keep
    the glide."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        shift_lines=True,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128,
        64,
        (
            ColorGroup(
                (40, 80, 160), (Stroke(4, 30, 123, 30), Stroke(4, 32, 123, 32)), 1
            ),
            ColorGroup((200, 40, 40), (Stroke(20, 40, 40, 40),), 1),
        ),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason

    sign.capture(profile.canvas)  # replay to the end of the job
    expected = (
        {(x, 30) for x in range(4, 124)}
        | {(x, 32) for x in range(4, 124)}
        | {(x, 40) for x in range(20, 41)}
    )
    assert set(sign.painted) == expected
    # One line proved the tool, the two long rows each drew one; the
    # 21-texel run is below the threshold and stayed a drag.
    assert sign.shift_lines_drawn == 3
    assert not controller.held_buttons
    assert not controller.held_keys


def test_a_band_on_a_measured_grid_goes_down_as_one_texel_rows() -> None:
    """Live (XXL, 2026-09-06): Size-3 bands left a half-transparent rim the
    export counted as unpainted, and every interim audit refilled tens of
    thousands of texels.  On a measured grid a band is three one-texel rows,
    each a Shift line when the tool is proven, and nothing is left to refill.
    """

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        shift_lines=True,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128,
        64,
        (
            ColorGroup(
                (40, 80, 160),
                (Stroke(4, 30, 123, 30),),
                360,
                brush_diameter=3,
            ),
        ),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason

    sign.capture(profile.canvas)
    executed = painter.executed_plan
    assert executed is not None
    assert all(group.brush_diameter == 1 for group in executed.color_groups)
    assert executed.stroke_count == 3
    assert set(sign.painted) == {(x, y) for x in range(4, 124) for y in (29, 30, 31)}
    # One line proved the tool; each of the three rows drew one.
    assert sign.shift_lines_drawn == 4
    assert not controller.held_buttons
    assert not controller.held_keys


def test_cursor_map_validation_accepts_only_isolated_corner_misses() -> None:
    """A hand-dragged canvas edge can exclude a corner without invalidating
    the export-measured interior map; an edge or interior miss still fails."""

    assert _only_isolated_corner_misses([(0, 0)], 512, 512)
    assert _only_isolated_corner_misses([(0, 0), (511, 511)], 512, 512)
    assert not _only_isolated_corner_misses([(0, 120)], 512, 512)
    assert not _only_isolated_corner_misses([(120, 120)], 512, 512)


def test_a_32_texel_shift_line_meets_the_documented_threshold() -> None:
    controller = MockInputController()
    controller.emits_real_input = False  # type: ignore[misc]
    painter = Painter(controller)

    painter._screen_stroke(
        (100, 100),
        (255, 100),  # 31 five-pixel intervals = 32 texels, inclusive
        _settings(),
        0,
        texel_pitch=5.0,
        line_tool=True,
    )

    assert any(
        event.kind == "key_down" and event.value == "SHIFT" for event in controller.events
    )


def test_runs_under_the_line_tool_badge_are_dragged_not_shift_lined() -> None:
    """Live (2026-09-07): Rust's "LINE TOOL ACTIVE" badge sits at the top of
    the painting UI while Shift is held, and on a sign framed large it lies
    over the top rows of the canvas, where it swallows the press or release
    of any line made under it.  The job finds the badge with one Shift-held
    capture, and every run that would start, end, or pass inside it is
    dragged instead; the rest of the sign keeps its Shift lines."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    assert profile.canvas is not None
    # Top-centre of the canvas, like the game's: over the first two texel rows.
    badge = ScreenRect(profile.canvas.left + 220, profile.canvas.top - 10, 200, 20)
    sign = ReplayingTexelSign(
        controller,
        profile,
        shift_lines=True,
        line_tool_badge=badge,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128,
        64,
        (
            ColorGroup(
                (40, 80, 160),
                (Stroke(4, 0, 123, 0), Stroke(4, 1, 123, 1), Stroke(4, 30, 123, 30)),
                1,
            ),
        ),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason

    found = painter._line_tool_badge
    assert found is not None
    # Only the part over the sign can be seen, and that part is covered.
    assert found.top <= max(badge.top, profile.canvas.top) and found.bottom >= badge.bottom
    assert found.left <= badge.left and found.right >= badge.right
    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, y) for x in range(4, 124) for y in (0, 1, 30)}
    assert set(sign.painted) == expected
    # One line proved the tool and the clear row drew one; the two rows
    # under the badge were dragged whole.
    assert sign.shift_lines_drawn == 2
    assert not controller.held_buttons
    assert not controller.held_keys


def test_a_sign_without_the_line_mechanic_keeps_painting_drags() -> None:
    """A Shift-held jump that paints only its two ends fails the probe, so
    every run is dragged exactly as before and Shift is never held again."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128,
        64,
        (ColorGroup((40, 80, 160), (Stroke(4, 30, 123, 30),), 1),),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason

    sign.capture(profile.canvas)  # replay to the end of the job
    assert set(sign.painted) == {(x, 30) for x in range(4, 124)}
    assert sign.shift_lines_drawn == 0
    holds = [
        event
        for event in controller.events
        if event.kind == "key_down" and event.value == "SHIFT"
    ]
    # Once to look for the badge, once for the probe's refused stroke.
    assert len(holds) == 2
    assert not controller.held_keys


class TimedMockController(MockInputController):
    """A mock controller that also remembers when each event happened.

    The hold-sensitive sign reads a press's duration from these times the
    way the game reads it from its frame clock.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.event_times: list[float] = []

    def _stamp_times(self) -> None:
        while len(self.event_times) < len(self.events):
            self.event_times.append(time.monotonic())

    def move_mouse(self, x, y):  # type: ignore[override]
        super().move_mouse(x, y)
        self._stamp_times()

    def mouse_down(self, button="left"):  # type: ignore[override]
        super().mouse_down(button)
        self._stamp_times()

    def mouse_up(self, button="left"):  # type: ignore[override]
        super().mouse_up(button)
        self._stamp_times()

    def press_key(self, key, *, hold_seconds=0.01):  # type: ignore[override]
        super().press_key(key, hold_seconds=hold_seconds)
        self._stamp_times()

    def key_down(self, key):  # type: ignore[override]
        super().key_down(key)
        self._stamp_times()

    def key_up(self, key):  # type: ignore[override]
        super().key_up(key)
        self._stamp_times()


@pytest.mark.timing
def test_the_press_hold_probe_adopts_the_shortest_hold_with_a_margin_step() -> None:
    """All candidates land on a forgiving sign, so the job's dabs run at the
    second-shortest hold - one proven step above the shortest clean one."""

    controller = TimedMockController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._PRESS_HOLD_PROBE_MIN_STROKES = 0  # type: ignore[misc]
    painter._PRESS_HOLD_PROBE_DOTS = 12  # type: ignore[misc]
    painter._PRESS_HOLD_PROBE_CANDIDATES = (0.03, 0.02, 0.012)  # type: ignore[misc]
    plan = PaintPlan(
        128,
        64,
        (
            ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(0, 0, 0, 0)), 1),
            ColorGroup((200, 40, 40), (Stroke(64, 40, 64, 40), Stroke(127, 63, 127, 63)), 1),
        ),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_press_hold_seconds == pytest.approx(0.02)

    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, 10) for x in range(10, 31)} | {(0, 0), (64, 40), (127, 63)}
    assert set(sign.painted) == expected


@pytest.mark.timing
def test_a_sign_that_drops_quick_presses_keeps_a_proven_longer_hold() -> None:
    """The descent stops at the first dropped dot: the adopted hold is the
    shortest clean one with a clean step below it, and painting stays exact."""

    controller = TimedMockController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        min_dab_hold=0.055,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._PRESS_HOLD_PROBE_MIN_STROKES = 0  # type: ignore[misc]
    painter._PRESS_HOLD_PROBE_DOTS = 12  # type: ignore[misc]
    # 30 ms cannot reach the sign's 55 ms threshold even with scheduler
    # slack; the two above it always land, because sleeps never undershoot.
    # 80 ms is clean but its step below dropped dots, so it carries no
    # margin: the probe settles on 100 ms, whose step below proved clean.
    painter._PRESS_HOLD_PROBE_CANDIDATES = (0.10, 0.08, 0.03)  # type: ignore[misc]
    plan = PaintPlan(
        128,
        64,
        (ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(64, 40, 64, 40)), 1),),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_press_hold_seconds == pytest.approx(0.10)

    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, 10) for x in range(10, 31)} | {(64, 40)}
    assert set(sign.painted) == expected


def test_the_press_hold_switch_keeps_the_floor_without_probing() -> None:
    controller = TimedMockController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._PRESS_HOLD_PROBE_MIN_STROKES = 0  # type: ignore[misc]
    plan = PaintPlan(
        128,
        64,
        (ColorGroup((40, 80, 160), (Stroke(0, 0, 0, 0),), 1),),
    )

    assert painter.start(plan, profile, _settings(measure_press_hold=False))
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_press_hold_seconds is None

    sign.capture(profile.canvas)  # replay to the end of the job
    assert set(sign.painted) == {(0, 0)}


def _record_color_picks(painter: Painter, controller: MockInputController) -> None:
    """Append a marker event after every colour pick, for a faithful sign."""

    original = painter._select_color

    def select(color, target, settings, epoch, **kwargs):  # type: ignore[no-untyped-def]
        original(color, target, settings, epoch, **kwargs)
        controller.events.append(InputEvent("select_color", value=tuple(color)))  # type: ignore[arg-type]

    painter._select_color = select  # type: ignore[method-assign]


def _record_drag_rates(painter: Painter, controller: MockInputController) -> None:
    """Append a marker with the commanded drag rate before every stroke."""

    original = painter._execute_stroke

    def execute(*args, **kwargs):  # type: ignore[no-untyped-def]
        controller.events.append(InputEvent("drag_rate", value=kwargs.get("drag_rate")))  # type: ignore[arg-type]
        return original(*args, **kwargs)

    painter._execute_stroke = execute  # type: ignore[method-assign]


def _presses_after_last_clear(controller: MockInputController, profile: CalibrationProfile):
    """(press position, moves while held) for every press after the sign was cleared."""

    presses: list[tuple[tuple[int, int], list[tuple[int, int]]]] = []
    position = (0, 0)
    down = False
    for event in controller.events:
        if event.kind == "move" and event.x is not None and event.y is not None:
            position = (event.x, event.y)
            if down:
                presses[-1][1].append(position)
        elif event.kind == "mouse_down":
            down = True
            if profile.clear_button.contains(*position):
                presses = []
                presses.append((position, []))
            else:
                presses.append((position, []))
        elif event.kind == "mouse_up":
            down = False
    canvas = profile.canvas
    return [
        p
        for p in presses
        if canvas.left - 2 <= p[0][0] <= canvas.left + canvas.width + 2
        and canvas.top - 2 <= p[0][1] <= canvas.top + canvas.height + 2
    ]


def test_a_native_lone_dab_is_one_stationary_press() -> None:
    """On a measured native grid a dab has no sideways reach: no micro-drag
    whose release could land in the neighbouring texel."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        128,
        64,
        (
            ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(0, 0, 0, 0)), 1),
            ColorGroup((200, 40, 40), (Stroke(64, 40, 64, 40), Stroke(127, 63, 127, 63)), 1),
        ),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None

    presses = _presses_after_last_clear(controller, profile)
    stationary = [p for p in presses if not p[1]]
    micro = [p for p in presses if p[1] and max(abs(m[0] - p[0][0]) + abs(m[1] - p[0][1]) for m in p[1]) <= 3]
    assert len(stationary) >= 3, presses  # the three lone dabs
    assert micro == [], micro
    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, 10) for x in range(10, 31)} | {(0, 0), (64, 40), (127, 63)}
    assert set(sign.painted) == expected


def _dab_plan() -> PaintPlan:
    dabs = tuple(Stroke(x, y, x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100))
    return PaintPlan(
        128,
        64,
        (
            ColorGroup((40, 80, 160), dabs, 1),
            ColorGroup((200, 40, 40), (Stroke(4, 40, 60, 40),), 1),
        ),
    )


def test_the_dab_probe_raises_the_one_cell_brush_until_lone_dabs_land() -> None:
    """Columns 20, 25 and 30 swallow the smallest brush; the probe sees its
    dots go missing there, steps the Size up until they land, and the job's
    dabs and runs then paint exactly."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        dead_columns=frozenset({20, 25, 30}),
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]
    painter._DAB_PROBE_DOTS = 24  # type: ignore[misc]
    plan = _dab_plan()

    assert painter.start(plan, profile, _settings())
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_detail_size == pytest.approx(1.5)

    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100)} | {
        (x, 40) for x in range(4, 61)
    }
    assert set(sign.painted) == expected


def test_the_dab_probe_reads_the_export_when_the_sign_has_one() -> None:
    """Live: the screen read the proven one-texel point press as 93 of 96
    and chose a sweep spilling into three neighbours per dab.  With a
    download button the dots are read from Rust's texel-exact export - here
    the dead columns show in it, so the Size still steps up until they land.
    """

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    sign = ReplayingTexelSign(
        controller,
        profile,
        dead_columns=frozenset({20, 25, 30}),
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    exports = 0

    def export():
        nonlocal exports
        exports += 1
        return sign.export()

    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]
    painter._DAB_PROBE_DOTS = 24  # type: ignore[misc]
    painter.use_export_reader(export)

    assert painter.start(_dab_plan(), profile, _settings())
    assert painter.wait(300.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_detail_size == pytest.approx(1.5)
    # A baseline and one export per Size tried (1.0 point, 1.0 sweep, 1.25
    # point, 1.25 sweep, 1.5 point), then the audits and touch-up's own.
    assert exports >= 6


def test_the_dab_probe_keeps_the_smallest_brush_when_every_dab_lands() -> None:
    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]
    painter._DAB_PROBE_DOTS = 24  # type: ignore[misc]

    assert painter.start(_dab_plan(), profile, _settings())
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_detail_size == pytest.approx(1.0)


def test_the_dab_probe_switch_leaves_the_one_cell_brush_unmeasured() -> None:
    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        dead_columns=frozenset({20, 25, 30}),
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]

    assert painter.start(_dab_plan(), profile, _settings(measure_dab_size=False))
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_detail_size is None
    sign.capture(profile.canvas)  # replay to the end of the job
    # Without the probe the dead columns stay bare - the failure the probe exists for.
    assert not any(column in {20, 25, 30} for column, _ in sign.painted)


def test_a_touch_up_only_job_raises_the_brush_for_holes_that_survive_a_pass() -> None:
    """A finished sign with holes the smallest brush cannot reach, touched up
    as it is: the job starts at its last stroke, so nothing is cleared or
    probed and every pass is a capture and a repaint - and a hole that
    survives a pass is repainted with the next Size up until it fills."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        dead_columns=frozenset({20, 25, 30}),
        faithful_colors=True,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    plan = _dab_plan()
    expected = {(x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100)} | {
        (x, 40) for x in range(4, 61)
    }

    # The nine-hour sign: painted without the dab probe, so the dead columns
    # came out bare.
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    _record_color_picks(painter, controller)
    assert painter.start(plan, profile, _settings(measure_dab_size=False))
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    sign.capture(profile.canvas)
    assert not any(column in {20, 25, 30} for column, _ in sign.painted)
    assert set(sign.painted) < expected
    grid = painter.measured_texel_grid
    model = painter.measured_brush_size_model
    assert grid is not None and model is not None

    # Touch it up as it is: the profile carries what the first job measured,
    # the job begins at its last stroke, and three passes are allowed.
    profile.metadata["texel_grid"] = grid.to_dict()
    profile.metadata["brush_size_model"] = model.to_dict()
    touch_up = _impatient(Painter(controller, screen_capture=sign.capture))
    _record_color_picks(touch_up, controller)
    assert touch_up.start(
        plan,
        profile,
        _settings(verify_passes=3),
        start_stroke=plan.stroke_count,
    )
    assert touch_up.wait(120.0)
    # The screen classifier still reports suspect cells after these repairs.
    # Even if the simulator says the coverage is complete, the painter has
    # no exact export to prove that and must report verification failure.
    assert touch_up.state is PainterState.ERROR, touch_up.state_reason
    assert "could not be verified as complete" in touch_up.state_reason
    # Pass 1 repainted at the smallest brush and missed; pass 2 raised it to
    # 1.25 and missed; pass 3 raised it to 1.5, which lands.
    assert touch_up.measured_detail_size == pytest.approx(1.5)

    sign.capture(profile.canvas)  # replay to the end of both jobs
    assert set(sign.painted) == expected
    assert not any(
        profile.clear_button.contains(*_position_at(controller, index))
        for index, event in enumerate(controller.events)
        if event.kind == "mouse_down" and index > _last_clear_index(controller, profile)
    )


def _position_at(controller: MockInputController, index: int) -> tuple[int, int]:
    position = (0, 0)
    for event in controller.events[: index + 1]:
        if event.kind == "move" and event.x is not None and event.y is not None:
            position = (event.x, event.y)
    return position


def _last_clear_index(controller: MockInputController, profile: CalibrationProfile) -> int:
    last = -1
    position = (0, 0)
    for index, event in enumerate(controller.events):
        if event.kind == "move" and event.x is not None and event.y is not None:
            position = (event.x, event.y)
        elif event.kind == "mouse_down" and profile.clear_button.contains(*position):
            last = index
    return last


def test_the_touch_up_brush_rises_only_when_repaints_did_not_take() -> None:
    import numpy as np

    from app.painter import PainterSettings, _Job

    controller = MockInputController()
    painter = Painter(
        controller,
        screen_capture=lambda rect: Image.new("RGB", (rect.width, rect.height)),
    )
    plan = _dab_plan()
    job = _Job(plan, object(), PainterSettings(apply_brush_size=True))  # type: ignore[arg-type]
    previous = np.zeros((64, 128), dtype=bool)
    previous[12, 20:60] = True  # 40 cells repainted last pass
    still = np.zeros((64, 128), dtype=bool)
    still[12, 20:25] = True  # 5 of them still wrong: below the floor of 10
    painter._escalate_touch_up_brush(job, 2, still, previous)
    assert painter.measured_detail_size is None
    still[12, 20:32] = True  # 12 still wrong: 30% of the 40, over both bars
    painter._escalate_touch_up_brush(job, 2, still, previous)
    assert painter.measured_detail_size == pytest.approx(1.25)
    painter._escalate_touch_up_brush(job, 3, still, previous)
    assert painter.measured_detail_size == pytest.approx(1.5)
    for _ in range(5):
        painter._escalate_touch_up_brush(job, 4, still, previous)
    assert painter.measured_detail_size == pytest.approx(2.0)  # the ladder's top
    # Off means off, whatever the holes say.
    quiet = _Job(plan, object(), PainterSettings(apply_brush_size=True, measure_dab_size=False))  # type: ignore[arg-type]
    painter._measured_detail_size = None
    painter._escalate_touch_up_brush(quiet, 2, still, previous)
    assert painter.measured_detail_size is None


@pytest.mark.timing
def test_the_stroke_gap_probe_adopts_the_shortest_gap_with_a_margin_step() -> None:
    """A sign that merges presses closer than 15 ms: the 4 ms batch loses
    dots, so the gap adopted is the shortest clean one with a clean step
    below it - and the artwork's dabs all land at it."""

    controller = TimedMockController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        min_gap_seconds=0.015,
        faithful_colors=True,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    # Frameless, not impatient: the between-strokes floor must stay so the
    # grid probe's own dots are kept apart on this sign.
    painter = _frameless(Painter(controller, screen_capture=sign.capture))
    _record_color_picks(painter, controller)
    painter._PRESS_HOLD_PROBE_MIN_STROKES = 0  # type: ignore[misc]
    painter._PRESS_HOLD_PROBE_DOTS = 12  # type: ignore[misc]
    painter._PRESS_HOLD_PROBE_CANDIDATES = (0.03, 0.02)  # type: ignore[misc]
    # Sleeps never undershoot, so 40 and 25 ms always clear the sign's 15 ms;
    # 4 ms plus any scheduler slack cannot reach it.
    painter._STROKE_GAP_PROBE_CANDIDATES = (0.040, 0.025, 0.004)  # type: ignore[misc]
    plan = PaintPlan(
        128,
        64,
        (ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(0, 0, 0, 0), Stroke(64, 40, 64, 40)), 1),),
    )

    assert painter.start(plan, profile, _settings(delay_between_strokes_seconds=0.05))
    assert painter.wait(120.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_stroke_gap_seconds == pytest.approx(0.040)

    sign.capture(profile.canvas)  # replay to the end of the job
    expected = {(x, 10) for x in range(10, 31)} | {(0, 0), (64, 40)}
    assert set(sign.painted) == expected


def test_the_drag_rate_probe_adopts_the_second_fastest_clean_rate() -> None:
    """The sign paints drags whole up to 700 texels/s: 250, 400 and 600 are
    clean and 900 is not, so 400 - the fastest with a proven step above
    it - is adopted, and the artwork's long run paints exactly at it."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        max_drag_texels_per_second=700.0,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._LONG_DRAG_MAX_TEXELS_PER_SECOND = 250.0  # type: ignore[misc]
    _record_drag_rates(painter, controller)
    plan = PaintPlan(
        128,
        64,
        (ColorGroup((40, 80, 160), (Stroke(4, 30, 123, 30),), 1),),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(120.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_drag_rate == pytest.approx(400.0)

    sign.capture(profile.canvas)  # replay to the end of the job
    assert set(sign.painted) == {(x, 30) for x in range(4, 124)}
    rates = [event.value for event in controller.events if event.kind == "drag_rate"]
    assert rates[-1] == pytest.approx(400.0)  # the artwork's run was commanded at it


def test_a_sign_that_only_takes_the_floor_rate_keeps_it() -> None:
    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        max_drag_texels_per_second=300.0,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._LONG_DRAG_MAX_TEXELS_PER_SECOND = 250.0  # type: ignore[misc]
    _record_drag_rates(painter, controller)
    plan = PaintPlan(128, 64, (ColorGroup((40, 80, 160), (Stroke(4, 30, 123, 30),), 1),))

    assert painter.start(plan, profile, _settings())
    assert painter.wait(120.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_drag_rate is None
    sign.capture(profile.canvas)
    assert set(sign.painted) == {(x, 30) for x in range(4, 124)}


def test_a_cleared_sign_teaches_the_profile_its_wood_for_later_touch_ups() -> None:
    """A job that clears the sign measures the wood; a later touch-up-only
    job on the same profile reads its holes against that colour."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        faithful_colors=True,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    _record_color_picks(painter, controller)
    plan = _dab_plan()

    assert painter.start(plan, profile, _settings())
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    measured = painter.measured_bare_color
    assert measured is not None and len(measured) == 3

    # What the GUI stores, and what a later job reads back.
    profile.metadata["bare_sign_color"] = list(measured)
    profile.metadata["texel_grid"] = painter.measured_texel_grid.to_dict()
    profile.metadata["brush_size_model"] = painter.measured_brush_size_model.to_dict()
    from app.painter import PaintingTarget

    assert PaintingTarget.from_profile(profile).bare_color == tuple(measured)


def _profile_with_download() -> CalibrationProfile:
    profile = _profile()
    profile.download_button = ScreenRect(880, 140, 24, 24)
    return profile


def test_stored_experimental_maps_do_not_restart_export_calibration(monkeypatch) -> None:
    from dataclasses import replace
    from app.texel_grid import TexelGridModel

    profile = _profile_with_download()
    grid = TexelGridModel(
        columns=128, rows=64, pitch_x=5.0, pitch_y=5.0,
        origin_x=100.0, origin_y=100.0,
        aim_columns=tuple((100 + 5 * u, 104 + 5 * u) for u in range(128)),
        aim_rows=tuple((100 + 5 * v, 104 + 5 * v) for v in range(64)),
    )
    target = replace(
        PaintingTarget.from_profile(profile), texel_grid=grid,
        brush_size_model=object(),
    )
    painter = Painter(MockInputController())
    job = _Job(_dab_plan(), target, _settings())

    def forbidden(*_args):
        pytest.fail("Stored export maps must not trigger input or export checks")

    monkeypatch.setattr(painter, "_check_stored_cursor_map", forbidden)
    monkeypatch.setattr(painter, "_move", forbidden)
    assert not painter._reuse_saved_calibration(job)
    painter._adopt_stored_texel_grid(job)
    assert job.texel_grid is None


def test_a_failed_exact_cursor_sweep_retries_then_stops_before_fallback() -> None:
    """The live Ornate Large failure must not become a staircase-painted job.

    Rust's export rejected the y sweep, but the old path accepted a 322-column
    staircase and forced it onto 320 columns.  That shifted the aim by two
    texels and a later touch-up made the damage worse.  An available exact
    export is authoritative: retry it for a transient drop, then refuse.
    """

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    target = PaintingTarget.from_profile(profile)
    painter = Painter(controller, screen_capture=lambda rect: Image.new("RGB", (rect.width, rect.height)))
    painter._EXPORT_CURSOR_SWEEP_ENABLED = True
    attempts: list[int] = []
    clears: list[int] = []

    def fail(_job: _Job):
        attempts.append(1)
        raise SweepError("y anchor is one texel off")

    painter._sweep_cursor_map = fail  # type: ignore[method-assign]
    painter._clear_canvas = (  # type: ignore[method-assign]
        lambda _job, quiet=False: clears.append(1)
    )
    job = _Job(_dab_plan(), target, _settings())

    with pytest.raises(RuntimeError, match="exact cursor map could not be proved"):
        painter._sweep_cursor_map_safely(job)

    assert len(attempts) == painter._SWEEP_ATTEMPTS == 2
    assert len(clears) == 2


def test_a_failed_native_export_touch_up_never_widens_the_brush() -> None:
    """Mostly missed re-aims mean the map is bad, not that Size 1 is too small.

    The observed run missed 94/96 probes, escalated to Size 2, then queued
    6,744 cells.  Stop at the bounded probe instead of overwriting neighbours.
    """

    controller = MockInputController()
    painter = Painter(
        controller,
        screen_capture=lambda rect: Image.new("RGB", (rect.width, rect.height)),
    )
    strokes = tuple(Stroke(x, y, x, y) for y in range(40) for x in range(40))
    plan = PaintPlan(40, 40, (ColorGroup((20, 40, 60), strokes, 1),))
    job = _Job(plan, object(), _settings())  # type: ignore[arg-type]
    rows, columns = np.mgrid[0:40, 0:40]
    mismatch = (rows % 2 == 0) & (columns % 2 == 0)
    indices = np.zeros((40, 40), dtype=np.int32)
    palette = ((20, 40, 60),)
    sampled = np.zeros((40, 40, 3), dtype=np.float32)
    export = SignExport(sampled.copy(), np.ones((40, 40), dtype=bool), "test")
    verdict = SimpleNamespace(cells=mismatch.copy(), count=int(mismatch.sum()))
    painter._execute_plan = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    painter._learn_cell_nudges = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    painter._measured_detail_size = 1.0

    left, _reference = painter._touch_up_probe_batches(
        job,
        mismatch,
        indices,
        palette,
        sampled,
        covered=1600,
        native=True,
        audit_number=1,
        read_sign=lambda _why: (verdict, sampled, export),
    )

    # The Size is not raised - a wider stamp would repaint the neighbours -
    # and the batch's unreachable cells are set aside so the rest of the
    # sign is still repaired, rather than the run stopping on them (live
    # 2026-09-06: a batch of dabs in a frame-covered texel column ended a
    # run with 1,803 repairable texels still bare).
    assert painter.measured_detail_size == pytest.approx(1.0)
    assert int(left.sum()) < int(mismatch.sum())


def test_the_touch_up_reads_the_export_and_re_aims_the_dabs_that_missed() -> None:
    """A finished sign whose cursor map is off by most of a texel in one band:
    the export shows exactly which cells are bare and where their dabs
    landed, and the touch-up re-aims those cells a pixel at a time until
    every one is painted - without ever widening the brush."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    sign = ReplayingTexelSign(
        controller,
        profile,
        faithful_colors=True,
        crossing_drags=True,  # the export path drags with one jump, as the game takes it
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    plan = _dab_plan()
    expected = {(x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100)} | {
        (x, 40) for x in range(4, 61)
    }
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter.use_export_reader(sign.export)
    _record_color_picks(painter, controller)
    assert painter.start(plan, profile, _settings(measure_dab_size=False))
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    sign.capture(profile.canvas)
    assert set(sign.painted) == expected
    grid = painter.measured_texel_grid; model = painter.measured_brush_size_model
    assert grid is not None and model is not None

    # The game's cursor map drifts: in the band of screen rows holding plan
    # row 30, every press lands one row lower than aimed.  The dabs on row
    # 30 - and only those - now miss, landing on row 31.
    y30 = grid.origin_y + 30.5 * grid.pitch_y
    sign.cursor_band = (y30 - 2.6, y30 + 2.6, 4.0)
    profile.metadata["texel_grid"] = grid.to_dict()
    profile.metadata["brush_size_model"] = model.to_dict()
    touch_up = _impatient(Painter(controller, screen_capture=sign.capture))
    touch_up.use_export_reader(sign.export)
    _record_color_picks(touch_up, controller)
    # Knock out row 30 first, as a dropped stroke would: repaint it bare.
    for x in (20, 25, 30, 61, 100):
        sign.painted.pop((x, 30), None)
    # (the sim replays events, so 'knocking out' is done by making the
    # original press land elsewhere: the band moves those dabs to row 31)
    assert touch_up.start(plan, profile, _settings(verify_passes=4), start_stroke=plan.stroke_count)
    assert touch_up.wait(120.0)
    assert touch_up.state is PainterState.COMPLETED, touch_up.state_reason
    assert touch_up.measured_detail_size in (None, 1.0)  # never widened
    final = sign.export()
    for x in (20, 25, 30, 61, 100):
        assert final.painted[30, x], f"row 30 texel {x} still bare"
    # and the re-aim was learned, not guessed with a bigger brush
    assert any(dy < 0 for (dx, dy) in touch_up._cell_nudges.values())


def _dot_and_run_plan() -> PaintPlan:
    """Lone dabs, short runs, a full-width row, and a coarse fill brush."""

    red, blue = (200, 30, 160), (40, 90, 230)
    return PaintPlan(
        128,
        64,
        (
            ColorGroup(red, (Stroke(0, 0, 127, 0), Stroke(3, 12, 3, 12), Stroke(20, 12, 27, 12), Stroke(127, 63, 127, 63)), 138),
            ColorGroup(blue, (Stroke(10, 30, 60, 30),), 153, brush_diameter=3),
        ),
    )


@pytest.mark.parametrize("reject_first_y_sweep", [False, True])
def test_with_an_export_the_job_sweeps_the_cursor_map_and_paints_every_texel_exactly(monkeypatch, reject_first_y_sweep) -> None:
    """The export path: the map is read pixel by pixel off the sign's own
    export, the plan goes down as one-texel rows with jump drags, and the
    export audit finds nothing to touch up - on a sign whose cursor map is
    shifted, stretched and jittered against the rectangle."""

    import app.painter as painter_module

    monkeypatch.setattr(Painter, "_EXPORT_CURSOR_SWEEP_ENABLED", True)

    original_reader = painter_module.attribute_sweep
    y_lanes = []

    def read_sweep(alpha, positions, lanes, **kwargs):
        if not kwargs["along_x"]:
            y_lanes.append(lanes)
            if reject_first_y_sweep and len(y_lanes) == 1:
                raise SweepError("no lattice a stride apart puts the y anchor on its texel")
        return original_reader(alpha, positions, lanes, **kwargs)

    monkeypatch.setattr(painter_module, "attribute_sweep", read_sweep)
    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    sign = ReplayingTexelSign(
        controller,
        profile,
        faithful_colors=True,
        crossing_drags=True,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
        cursor_pitch=(5.03, 5.0),
    )
    plan = _dot_and_run_plan()
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._MIN_PRESS_SECONDS = 0.0  # type: ignore[misc]
    painter.use_export_reader(sign.export)
    _record_color_picks(painter, controller)
    assert painter.start(plan, profile, _settings(verify_passes=2))
    assert painter.wait(120.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None and grid.swept, "the map should come from the export sweep"
    if reject_first_y_sweep:
        assert y_lanes[:2] == [8, 16]
    assert (grid.columns, grid.rows) == (128, 64)
    executed = painter.executed_plan
    assert executed is not None and all(g.brush_diameter == 1 for g in executed.color_groups)
    from app.verification import plan_layers

    indices, _under, palette = plan_layers(executed)
    final = sign.export()
    import numpy as np

    covered = indices >= 0
    assert final.painted[covered].all(), "every planned texel is painted"
    assert not final.painted[~covered].any(), "no texel outside the plan is painted"
    for index, color in enumerate(palette):
        cells = indices == index
        assert (final.rgb[cells] == np.asarray(color, dtype=np.float32)).all()


@pytest.mark.parametrize("has_download", [False, True])
def test_a_probe_that_miscounts_is_held_to_the_profiles_sign_size(monkeypatch, has_download) -> None:
    """The live XXL failure: no usable export sweep, and a staircase ladder
    that locks a wrong pitch and counts 1024 texels as 978.  The profile
    names the sign, so its texture size is known; the grid is re-placed on
    it from the edge stamps and the dabs land on their texels."""

    from dataclasses import replace

    from app import texel_grid

    real = texel_grid.refine_pitch

    def skewed(base, rungs, coarse):
        ladder = real(base, rungs, coarse)
        return replace(ladder, pitch=ladder.pitch * 1.06)

    monkeypatch.setattr(texel_grid, "refine_pitch", skewed)
    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download() if has_download else _profile()
    profile.metadata["sign_texture_size"] = [128, 64]
    sign = ReplayingTexelSign(
        controller,
        profile,
        faithful_colors=True,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    def forbidden_sweep(*_args):
        pytest.fail("Normal startup must not run or retry the experimental export sweep")

    monkeypatch.setattr(painter, "_sweep_cursor_map", forbidden_sweep)
    monkeypatch.setattr(painter, "_check_stored_cursor_map", forbidden_sweep)
    if has_download:
        painter.use_export_reader(sign.export)
    _record_color_picks(painter, controller)
    plan = _dab_plan()
    assert painter.start(plan, profile, _settings(measure_dab_size=False))
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None and (grid.columns, grid.rows) == (128, 64)
    assert not grid.swept
    assert painter.executed_plan is None, "Normal calibration must not crop or expand the plan"
    assert abs(grid.pitch_x - 5.02) < 0.02 and abs(grid.pitch_y - 5.01) < 0.02
    sign.capture(profile.canvas)
    expected = {(x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100)} | {
        (x, 40) for x in range(4, 61)
    }
    assert set(sign.painted) == expected


def test_the_export_places_the_grid_in_a_texture_the_frame_hides_part_of() -> None:
    """Live (ornate XXL, 2026-09-07): the frame hides ten to twelve texels of
    the 1024x512 texture on every side.  The grid counts the texels the sign
    shows; the profile's catalogue names the whole texture, and the count,
    short of it but self-consistent, stands.  The anchor dots then turn up
    in the export at an offset, the grid is placed there, and every export
    of the job - the timing probe's, the dab probe's, the audits' - is read
    through that window, so the job is texel-exact end to end."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    profile.metadata["sign_texture_size"] = [150, 75]
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
        texture_margin=(10, 6, 12, 5),
    )
    reads = 0

    def export():
        nonlocal reads
        reads += 1
        return sign.export()

    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]
    painter.use_export_reader(export)

    assert painter.start(_dab_plan(), profile, _settings())
    assert painter.wait(300.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None and grid.anchored
    assert (grid.columns, grid.rows) == (128, 64)
    assert grid.texture_size == (150, 75)
    assert (grid.texture_offset_x, grid.texture_offset_y) == (10, 6)
    assert painter.measured_export_lag_seconds == pytest.approx(Painter._EXPORT_LAG_WAITS[0])
    assert painter.measured_detail_size == pytest.approx(1.0)  # proved on the export
    assert reads > 2
    sign.capture(profile.canvas)
    expected = {(x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100)} | {
        (x, 40) for x in range(4, 61)
    }
    assert set(sign.painted) == expected
    # The stored grid carries its place in the texture for the next job.
    from app.texel_grid import TexelGridModel

    assert TexelGridModel.from_dict(grid.to_dict()) == grid


def test_the_export_audit_re_aims_rows_the_screen_audit_cannot_see() -> None:
    """Live (ornate XXL, 2026-09-07 19:22): after the screen audit called 3 of
    1,000 columns off, the export showed a fifth of every probe's dots one
    texel from their target, and the dab probe refused the job.  A band of
    rows whose presses land one row lower than aimed - too small a shift for
    the screen to see at this pitch - is found in the export and nudged
    before any artwork, so the timing and dab probes then land every dot
    and the picture goes down where the plan put it."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
        texture_margin=(10, 6, 12, 5),
    )
    # Presses in the band of screen rows holding texel rows 28-32 land a
    # row lower than aimed.
    y_low = 100.8 + 28 * 5.01
    y_high = 100.8 + 33 * 5.01
    sign.cursor_band = (y_low, y_high, 5.0)
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]
    painter.use_export_reader(sign.export)

    assert painter.start(_dab_plan(), profile, _settings())
    assert painter.wait(300.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None and grid.anchored
    assert grid.aim_nudge_y and any(grid.aim_nudge_y[v] < 0 for v in range(28, 33))
    sign.capture(profile.canvas)
    expected = {(x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100)} | {
        (x, 40) for x in range(4, 61)
    }
    assert set(sign.painted) == expected
    assert painter.measured_detail_size == pytest.approx(1.0)


def test_a_plan_nearly_the_signs_size_is_resampled_onto_its_texels() -> None:
    """Live on the XXL ornate frame: a 906x491 plan, made at a grid an earlier
    job had miscounted, met a job that measured 1024x512.  Stretched to fit,
    every stroke was still one texel tall, so a texel row went bare every two
    dozen and the picture came out in horizontal streaks.  Such a plan is now
    laid out on the measured grid's texels like any other - every texel
    painted once, in the colour of the cell its centre falls in - and the
    job paints it whole."""

    from app.native_plan import nativize_plan
    from app.verification import plan_layers

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    # 113x61 cells on 128x64 texels: 1.13 x 1.05 texels a cell.
    plan = PaintPlan(
        113,
        61,
        (
            ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(0, 0, 0, 0)), 1),
            ColorGroup((200, 40, 40), (Stroke(60, 40, 60, 40), Stroke(112, 60, 112, 60)), 1),
        ),
    )

    assert painter.start(plan, profile, _settings())
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    grid = painter.measured_texel_grid
    assert grid is not None and (grid.columns, grid.rows) == (128, 64)
    executed = painter.executed_plan
    assert executed is not None and (executed.width, executed.height) == (128, 64)
    indices, _under, _palette = plan_layers(nativize_plan(plan, 128, 64))
    expected = {(int(u), int(v)) for v, u in zip(*np.nonzero(indices >= 0))}
    sign.capture(profile.canvas)
    assert set(sign.painted) == expected


def test_a_resumed_session_planned_at_another_texel_count_carries_on_resampled() -> None:
    """The same stale plan reopened from its session: the resumed job adopts
    the profile's stored grid without stamping anything, lays the plan out on
    the grid's texels, and carries on from its place - the sign is neither
    cleared nor re-probed, and the rest of the picture goes down as texel
    rows rather than stretched bands."""

    from app.native_plan import nativize_with_origins
    from app.verification import plan_layers

    sign_kwargs = dict(
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    stored = _measure_grid_on(sign_kwargs)

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile()
    profile.metadata["texel_grid"] = stored
    sign = ReplayingTexelSign(controller, profile, **sign_kwargs)
    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    plan = PaintPlan(
        113,
        61,
        (
            ColorGroup((40, 80, 160), (Stroke(10, 10, 30, 10), Stroke(0, 0, 0, 0)), 1),
            ColorGroup((200, 40, 40), (Stroke(60, 40, 60, 40), Stroke(112, 60, 112, 60)), 1),
        ),
    )

    assert painter.start(plan, profile, _settings(verify_passes=0), start_stroke=2)
    assert painter.wait(30.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    native, origins = nativize_with_origins(plan, 128, 64)
    indices, _under, _palette = plan_layers(native)
    remaining = {
        (min(s.start_x, s.end_x) + k, s.start_y)
        for group in native.color_groups
        for s in group.strokes
        for k in range(abs(s.end_x - s.start_x) + 1)
    }
    # Only the strokes from the resumed place on (the red ones) were painted.
    red = {
        (min(s.start_x, s.end_x) + k, s.start_y)
        for s in native.color_groups[1].strokes
        for k in range(abs(s.end_x - s.start_x) + 1)
    }
    sign.capture(profile.canvas)
    assert set(sign.painted) == red
    assert red and red <= remaining
    # Neither the clear control nor the Size field was touched on the
    # half-painted sign.
    positions = []
    position = (0, 0)
    for event in controller.events:
        if event.kind == "move" and event.x is not None and event.y is not None:
            position = (event.x, event.y)
        elif event.kind == "mouse_down":
            positions.append(position)
    assert profile.clear_button is not None
    assert not any(profile.clear_button.contains(*p) for p in positions)


def test_every_plan_on_a_measured_grid_is_laid_out_as_texel_rows(monkeypatch) -> None:
    """A plan a texel or two off the grid is resampled to match exports;
    a coarser plan (a lower preset) and a finer one (planned for the texture
    the frame hides part of) are both resampled onto the grid's texels - no
    plan is stretched with its bands, and none is refused.  Live (ornate
    XXL, 2026-09-07) a 512x257 plan painted with its 5-cell bands left 6,800
    texels bare along every band seam."""

    from app.native_plan import is_native
    from app.texel_grid import TexelGridModel

    controller = MockInputController()
    profile = _profile()
    assert profile.canvas is not None
    canvas = profile.canvas
    painter = Painter(controller)
    groups = (
        ColorGroup((40, 80, 160), (Stroke(0, 0, 9, 0), Stroke(3, 3, 3, 3)), 11, brush_diameter=3),
    )
    grid = TexelGridModel(
        columns=128,
        rows=64,
        pitch_x=canvas.width / 128,
        pitch_y=canvas.height / 64,
        origin_x=float(canvas.left),
        origin_y=float(canvas.top),
    )
    for size, expected in (
        ((128, 64), (128, 64)),
        ((127, 63), (128, 64)),  # even a one-texel difference must match exports
        ((128, 65), (128, 64)),  # regression: plan one row taller than export
        ((64, 32), (128, 64)),  # a coarser preset
        ((100, 50), (128, 64)),
        ((140, 70), (128, 64)),  # finer than the sign shows
        ((120, 64), (128, 64)),
    ):
        painter.configure(PaintPlan(*size, groups), profile, _settings())
        job = painter._job
        assert job is not None
        job.texel_grid = grid
        painter._adopt_native_plan(job)
        assert (job.plan.width, job.plan.height) == expected, size
        assert is_native(job.plan, *expected), size
        assert job.stroke_origins is not None and len(job.stroke_origins) == job.plan.stroke_count
        assert job.original_total == 2
        # The reconciled plan must accept exact verification, including when
        # calibration trimmed just one row from the original dimensions.
        import numpy as np
        from app.sign_export import SignExport

        export = SignExport(
            rgb=np.zeros((64, 128, 3), dtype=np.float32),
            painted=np.ones((64, 128), dtype=bool),
            source="simulated",
        )
        monkeypatch.setattr(painter, "_export_texture", lambda *a, **kw: export)
        assert painter._export_sign(job, 0, why="regression") is export

    # Without a grid the plan is left as it is: the brush-model aim stretches it.
    painter.configure(PaintPlan(64, 32, groups), profile, _settings())
    job = painter._job
    assert job is not None
    job.texel_grid = None
    painter._adopt_native_plan(job)
    assert (job.plan.width, job.plan.height) == (64, 32)


def test_frame_covered_edge_texels_are_left_out_of_the_plan() -> None:
    """Live (Ornate Frame Large, 2026-09-06): the frame overlaps the texture,
    so texel row 0 wanted the cursor at y 203.8 on a sign starting at y 207
    and column 319 wanted x 1733.9 on one ending at x 1730.  All 576 of those
    texels came back bare in the export, and the touch-up - handed 256 lone
    dabs in column 319 that no aim could land - called the cursor map broken
    and stopped with 1,803 repairable texels still bare.  Edges the cursor
    cannot address are dropped from the plan; the reachable ones stay."""

    from types import SimpleNamespace

    from app.texel_grid import TexelGridModel

    grid = TexelGridModel(
        columns=320,
        rows=256,
        pitch_x=4.6148,
        pitch_y=4.0120,
        origin_x=253.97,
        origin_y=206.32,
        aim_pitch_x=4.6255,
        aim_pitch_y=4.0257,
        aim_origin_x=256.08,
        aim_origin_y=201.74,
    )
    painter = Painter(MockInputController())
    job = SimpleNamespace(
        target=SimpleNamespace(canvas=ScreenRect(252, 207, 1479, 1029)),
        unreachable_columns=(),
        unreachable_rows=(),
    )
    painter._find_unreachable_edges(job, grid)  # type: ignore[arg-type]
    assert job.unreachable_columns == (319,)
    assert job.unreachable_rows == (0,)

    # A sign whose every texel is addressable loses nothing.
    roomy = TexelGridModel(
        columns=128,
        rows=64,
        pitch_x=5.0,
        pitch_y=5.0,
        origin_x=100.0,
        origin_y=100.0,
        aim_pitch_x=5.0,
        aim_pitch_y=5.0,
        aim_origin_x=100.0,
        aim_origin_y=100.0,
    )
    open_job = SimpleNamespace(
        target=SimpleNamespace(canvas=ScreenRect(100, 100, 640, 320)),
        unreachable_columns=(),
        unreachable_rows=(),
    )
    painter._find_unreachable_edges(open_job, roomy)  # type: ignore[arg-type]
    assert open_job.unreachable_columns == ()
    assert open_job.unreachable_rows == ()


def test_a_shift_line_holds_each_end_a_frame_whatever_the_dab_hold_proved() -> None:
    """Live (2026-09-06): the export timing probe proved a 12 ms dab hold,
    the line stroke borrowed it, and the line probe then painted 0 of 158
    texels - the game never sampled the button down at the start.  A Shift
    line's press and release dwell the frame a drag does."""

    controller = MockInputController()
    controller.emits_real_input = False  # type: ignore[misc]
    painter = Painter(controller)
    painter._measured_press_hold_seconds = 0.012
    settings = _settings(mouse_down_duration_seconds=0.07, measure_press_hold=True)
    assert painter._press_hold_seconds(settings) == pytest.approx(0.012)

    sleeps: list[float] = []
    painter._interruptible_sleep = lambda seconds, **_kw: sleeps.append(seconds)  # type: ignore[method-assign]
    painter._line_stroke((100, 100), (400, 100), settings, 0)

    assert len(sleeps) == 2, sleeps  # press held at the start, then at the end
    assert all(hold == pytest.approx(0.07) for hold in sleeps), sleeps
    assert not controller.held_buttons and not controller.held_keys


def _stale_export(columns: int = 128, rows: int = 64):
    """Rust's export as the server's copy before any upload arrived: bare."""

    import numpy as np

    from app.sign_export import SignExport

    return SignExport(
        rgb=np.zeros((rows, columns, 3), dtype=np.float32),
        painted=np.zeros((rows, columns), dtype=bool),
        source="stale",
    )


def test_a_lagging_export_sets_the_wait_every_export_of_the_job_takes() -> None:
    """Live (XXL, 2026-09-06 22:25): three seconds after 400 dots the export
    showed one of them, at every hold tried, and the dab probe reading the
    same export refused the job.  The lag probe reads the export after each
    wait in turn until it shows the dots, and that wait is what the job's
    exports settle for from then on."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    reads = 0

    def export():
        nonlocal reads
        reads += 1
        return _stale_export() if reads == 1 else sign.export()

    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]
    painter.use_export_reader(export)

    assert painter.start(_dab_plan(), profile, _settings())
    assert painter.wait(300.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_export_lag_seconds == pytest.approx(Painter._EXPORT_LAG_WAITS[1])
    assert painter._export_settle_seconds() == pytest.approx(Painter._EXPORT_LAG_WAITS[1])
    # The export went on being read once it had caught up.
    assert reads > 2
    assert painter.measured_detail_size == pytest.approx(1.0)


def test_an_export_that_never_catches_up_is_left_alone_and_the_job_still_paints() -> None:
    """The same sign when the export never shows the dots: it is not read
    again on this job - not by the probes, not by an audit - and the painting
    goes ahead on the screen probes, as it did before the export existed."""

    controller = MockInputController()
    controller.emits_real_input = True  # type: ignore[misc]
    profile = _profile_with_download()
    sign = ReplayingTexelSign(
        controller,
        profile,
        columns=128,
        rows=64,
        origin=(99.4, 100.8),
        pitch=(5.02, 5.01),
        cursor_shift=(1.3, -0.7),
    )
    reads = 0

    def export():
        nonlocal reads
        reads += 1
        return _stale_export()

    painter = _impatient(Painter(controller, screen_capture=sign.capture))
    painter._DAB_PROBE_MIN_DABS = 0  # type: ignore[misc]
    painter._DAB_PROBE_DOTS = 24  # type: ignore[misc]
    painter.use_export_reader(export)

    assert painter.start(_dab_plan(), profile, _settings(interim_audit_seconds=1.0))
    assert painter.wait(60.0)
    assert painter.state is PainterState.COMPLETED, painter.state_reason
    assert painter.measured_export_lag_seconds is None
    assert reads == len(Painter._EXPORT_LAG_WAITS)
    assert painter.measured_detail_size == pytest.approx(1.0)  # proved on the screen
    sign.capture(profile.canvas)
    expected = {(x, y) for y in (12, 30, 50) for x in (20, 25, 30, 61, 100)} | {
        (x, 40) for x in range(4, 61)
    }
    assert set(sign.painted) == expected


def test_run_end_presses_hold_the_first_texel_and_press_the_last() -> None:
    """With the drag-end presses proved on a sign, a run is held on its first
    texel before the path moves and pressed once more on its last texel after
    the release; without the proof a run stays one press."""

    controller = MockInputController()
    painter = _impatient(Painter(controller))
    settings = _settings()
    epoch = painter._pause_generation_value()

    painter._measured_drag_end_press = True
    painter._screen_stroke((100, 50), (140, 50), settings, epoch, texel_pitch=4.0)
    kinds = [e.kind for e in controller.events if e.kind in ("mouse_down", "mouse_up", "move")]
    downs = [i for i, k in enumerate(kinds) if k == "mouse_down"]
    assert len(downs) == 2 and kinds.count("mouse_up") == 2, kinds
    assert "move" not in kinds[downs[1]:], kinds  # the last press is stationary
    last_move = [e for e in controller.events if e.kind == "move"][-1]
    assert (last_move.x, last_move.y) == (140, 50)

    controller.events.clear()
    painter._measured_drag_end_press = False
    painter._screen_stroke((100, 50), (140, 50), settings, epoch, texel_pitch=4.0)
    presses = [e.kind for e in controller.events if e.kind in ("mouse_down", "mouse_up")]
    assert presses == ["mouse_down", "mouse_up"], presses


def test_short_runs_go_down_as_point_presses_once_the_hold_is_proved() -> None:
    """A two-texel run is two proven dabs, not a drag with a frame dwell; a
    three-texel run only once the sign drops drag ends (both ends would be
    pressed anyway); without a proved hold every run stays a drag."""

    controller = MockInputController()
    painter = _impatient(Painter(controller))
    settings = _settings(measure_press_hold=True)
    epoch = painter._pause_generation_value()

    def presses() -> list[tuple[str, tuple[int, int] | None]]:
        out = []
        position = None
        for e in controller.events:
            if e.kind == "move":
                position = (e.x, e.y)
            elif e.kind in ("mouse_down", "mouse_up"):
                out.append((e.kind, position))
        return out

    painter._measured_press_hold_seconds = 0.0
    painter._screen_stroke((100, 50), (104, 50), settings, epoch, texel_pitch=4.0)
    downs = [p for k, p in presses() if k == "mouse_down"]
    assert downs == [(100, 50), (104, 50)], presses()
    assert presses()[1][1] == (100, 50)  # the first press is released before the move

    controller.events.clear()
    painter._screen_stroke((100, 50), (108, 50), settings, epoch, texel_pitch=4.0)
    assert [p for k, p in presses() if k == "mouse_down"] == [(100, 50)]  # three texels: a drag

    controller.events.clear()
    painter._measured_drag_end_press = True
    painter._screen_stroke((100, 50), (108, 50), settings, epoch, texel_pitch=4.0)
    assert [p for k, p in presses() if k == "mouse_down"] == [(100, 50), (104, 50), (108, 50)]

    controller.events.clear()
    painter._measured_drag_end_press = False
    painter._measured_press_hold_seconds = None  # no probe: the frame-floor hold
    painter._screen_stroke((100, 50), (104, 50), settings, epoch, texel_pitch=4.0)
    assert [p for k, p in presses() if k == "mouse_down"] == [(100, 50)]


def test_repeated_interim_refills_are_deferred_to_final_verification() -> None:
    import numpy as np

    from app.painter import PainterSettings, _Job

    painter = Painter(MockInputController())
    job = _Job(_dab_plan(), object(), PainterSettings())  # type: ignore[arg-type]
    miss = np.zeros((64, 128), dtype=bool)
    miss[10, 20:25] = True
    first = painter._limit_interim_refills(job, miss, "audit 1")
    assert first.sum() == 5 and job.deferred_refill_cells is None
    second = painter._limit_interim_refills(job, miss, "audit 2")
    assert second.sum() == 5 and job.deferred_refill_cells is None
    third = painter._limit_interim_refills(job, miss, "audit 3")
    assert third.sum() == 0
    assert job.deferred_refill_cells is not None and job.deferred_refill_cells.sum() == 5
    # A fresh hole elsewhere is still refilled.
    miss[30, 40] = True
    fourth = painter._limit_interim_refills(job, miss, "audit 4")
    assert fourth.sum() == 1 and fourth[30, 40]
