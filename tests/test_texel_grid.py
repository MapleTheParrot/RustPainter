from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from app.models import ScreenRect
from app.texel_grid import (
    GridProbePlan,
    TexelGridModel,
    audit_cursor_map,
    find_quad_edges,
    fit_staircase,
    ladder_offsets,
    measure_grid,
    stamp_diff,
)


class SimulatedSign:
    """A texture drawn on a quad with bilinear filtering, stamped per texel.

    ``cursor_shift`` is where the game's cursor-to-texel mapping sits relative
    to the texel lattice, and ``stamp_offset`` how many texels away from the
    cursor's texel the stamp actually lands - both of which a live sign was
    seen to do, and both of which the probe has to measure rather than
    assume.  ``snap=False`` paints a stamp centred wherever the cursor is,
    which is what a sign with no texel grid would look like.
    """

    def __init__(
        self,
        columns: int,
        rows: int,
        *,
        origin: tuple[float, float],
        pitch: tuple[float, float],
        cursor_shift: tuple[float, float] = (0.0, 0.0),
        stamp_offset: tuple[int, int] = (0, 0),
        cursor_pitch: tuple[float, float] | None = None,
        cursor_shear: tuple[float, float] = (0.0, 0.0),
        cursor_quantum: float = 0.0,
        snap: bool = True,
        seed: int = 1,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.columns, self.rows = columns, rows
        self.origin, self.pitch = origin, pitch
        # The game maps the cursor over a slightly different rectangle than
        # it draws the texture on, so the cursor's texel pitch can differ.
        self.cursor_pitch = cursor_pitch or pitch
        # A cursor ray-cast onto the sign in the world can be sheared
        # against the flat canvas: column boundaries slide with y.
        self.cursor_shear = cursor_shear
        self.cursor_shift, self.stamp_offset, self.snap = cursor_shift, stamp_offset, snap
        # A DPI-scaled display quantizes the game's cursor reads: physical
        # pixels collapse onto logical ones in steps of the scale factor.
        self.cursor_quantum = cursor_quantum
        base = np.array([214, 204, 186], dtype=np.float32)
        self.texture = base + rng.normal(0.0, 4.0, (rows, columns, 3)).astype(np.float32)
        self.dabs = 0
        # A continuous stamp needs a finer canvas; keep unsnapped paint at
        # four samples per texel.
        self._fine = 4
        self._overlay = np.zeros((rows * self._fine, columns * self._fine, 4), np.float32)

    @property
    def quad(self) -> tuple[float, float, float, float]:
        ox, oy = self.origin
        return ox, oy, ox + self.columns * self.pitch[0], oy + self.rows * self.pitch[1]

    def landing_texel(self, x: float, y: float) -> tuple[int, int] | None:
        """Which texel a cursor at ``(x, y)`` stamps, or None off the texture."""

        ox, oy = self.origin
        px, py = self.pitch
        if self.cursor_quantum:
            quantum = self.cursor_quantum
            x = math.floor(x / quantum) * quantum
            y = math.floor(y / quantum) * quantum
        if not (ox <= x < ox + self.columns * px and oy <= y < oy + self.rows * py):
            return None
        cx, cy = self.cursor_pitch
        sx, sy = self.cursor_shear
        column = math.floor((x - ox - self.cursor_shift[0] - sx * (y - oy)) / cx) + self.stamp_offset[0]
        row = math.floor((y - oy - self.cursor_shift[1] - sy * (x - ox)) / cy) + self.stamp_offset[1]
        if 0 <= column < self.columns and 0 <= row < self.rows:
            return column, row
        return None

    def dab(self, x: float, y: float, color=(200, 30, 160)) -> None:
        ox, oy = self.origin
        px, py = self.pitch
        # The game takes paint clicks on the texture and nowhere else.
        if not (ox <= x < ox + self.columns * px and oy <= y < oy + self.rows * py):
            self.dabs += 1
            return
        if self.snap:
            landed = self.landing_texel(x, y)
            if landed is not None:
                column, row = landed
                self.texture[row, column] = color
        else:
            fx = (x - ox) / px * self._fine
            fy = (y - oy) / py * self._fine
            radius = 0.6 * self._fine
            ys, xs = np.mgrid[0 : self.rows * self._fine, 0 : self.columns * self._fine]
            inside = (xs + 0.5 - fx) ** 2 + (ys + 0.5 - fy) ** 2 <= radius**2
            self._overlay[inside, :3] = color
            self._overlay[inside, 3] = 1.0
        self.dabs += 1

    def _texel_image(self) -> np.ndarray:
        if not self.snap and self._overlay[:, :, 3].any():
            fine = np.repeat(np.repeat(self.texture, self._fine, 0), self._fine, 1)
            alpha = self._overlay[:, :, 3:4]
            return fine * (1 - alpha) + self._overlay[:, :, :3] * alpha
        return self.texture

    def capture(self, rect) -> Image.Image:
        """Render the quad into a capture of ``rect`` with a dark panel around it."""

        image = np.full((rect.height, rect.width, 3), 58.0, dtype=np.float32)
        texels = self._texel_image()
        rows, columns = texels.shape[:2]
        ox, oy = self.origin
        px = self.pitch[0] * self.columns / columns
        py = self.pitch[1] * self.rows / rows
        xs = np.arange(rect.width) + rect.left + 0.5
        ys = np.arange(rect.height) + rect.top + 0.5
        u = (xs - ox) / px - 0.5
        v = (ys - oy) / py - 0.5
        inside_x = (xs >= ox) & (xs <= ox + self.columns * self.pitch[0])
        inside_y = (ys >= oy) & (ys <= oy + self.rows * self.pitch[1])
        u0 = np.clip(np.floor(u).astype(int), 0, columns - 1)
        u1 = np.clip(u0 + 1, 0, columns - 1)
        fu = np.clip(u - np.floor(u), 0, 1)[None, :, None]
        v0 = np.clip(np.floor(v).astype(int), 0, rows - 1)
        v1 = np.clip(v0 + 1, 0, rows - 1)
        fv = np.clip(v - np.floor(v), 0, 1)[:, None, None]
        top = texels[v0][:, u0] * (1 - fu) + texels[v0][:, u1] * fu
        bottom = texels[v1][:, u0] * (1 - fu) + texels[v1][:, u1] * fu
        rendered = top * (1 - fv) + bottom * fv
        mask = inside_y[:, None] & inside_x[None, :]
        image[mask] = rendered[mask]
        return Image.fromarray(np.clip(np.rint(image), 0, 255).astype(np.uint8), "RGB")


def _probe(sign: SimulatedSign, canvas: ScreenRect, *, with_edges: bool = True, **grid_kwargs):
    colors = [(200, 30, 160), (30, 200, 60), (40, 90, 230), (240, 180, 20)]
    batches = {"count": 0}

    def stamp_batch(plan: GridProbePlan) -> np.ndarray:
        before = sign.capture(canvas)
        color = colors[batches["count"] % len(colors)]
        batches["count"] += 1
        for x, y in plan.points:
            # The painter keeps the mouse on the texture, within a pixel of
            # the calibrated rectangle; the harness keeps the same promise.
            x = min(max(math.floor(x), canvas.left - 1), canvas.left + canvas.width)
            y = min(max(math.floor(y), canvas.top - 1), canvas.top + canvas.height)
            sign.dab(x, y, color)
        after = sign.capture(canvas)
        return stamp_diff(before, after)

    edges = None
    if with_edges:
        margin = 12
        wide = ScreenRect(
            canvas.left - margin, canvas.top - margin, canvas.width + 2 * margin, canvas.height + 2 * margin
        )
        found = find_quad_edges(
            np.asarray(sign.capture(wide), dtype=np.float32),
            (margin, margin, margin + canvas.width, margin + canvas.height),
            margin - 2,
        )
        edges = tuple(None if e is None else e + (wide.left if i % 2 == 0 else wide.top) for i, e in enumerate(found))
    pitch_hint = canvas.height / 300.0
    return measure_grid(
        canvas, stamp_batch, pitch_hint=pitch_hint, stamp_hint=pitch_hint, edges=edges, **grid_kwargs
    )


def _assert_aim_lands(sign: SimulatedSign, grid: TexelGridModel) -> None:
    """Aiming at texel centres plus the measured offset must paint those texels."""

    for column, row in ((3, 5), (grid.columns // 2, grid.rows // 3), (grid.columns - 4, grid.rows - 3), (2, grid.rows - 2), (grid.columns - 3, 2)):
        x, y = grid.cursor_point(column + 0.5, row + 0.5)
        before = sign.texture.copy()
        sign.dab(math.floor(x), math.floor(y), (1, 2, 3))
        changed = np.argwhere(np.any(sign.texture != before, axis=2))
        assert changed.tolist() == [[row, column]], (column, row, changed.tolist())


def test_grid_is_counted_exactly_from_a_hand_dragged_rectangle() -> None:
    sign = SimulatedSign(320, 320, origin=(286.3, 135.7), pitch=(4.4125, 4.3906))
    # The rectangle is a couple of pixels outside the quad on every side, as
    # one dragged to the visible edge would be.
    canvas = ScreenRect(284, 134, 1417, 1409)
    grid = _probe(sign, canvas)
    assert (grid.columns, grid.rows) == (320, 320)
    assert abs(grid.origin_x - 286.3) < 0.3
    assert abs(grid.origin_y - 135.7) < 0.3
    assert abs(grid.pitch_x - 4.4125) < 0.002
    assert abs(grid.pitch_y - 4.3906) < 0.002
    assert grid.from_edges
    _assert_aim_lands(sign, grid)


def test_a_stamp_offset_and_cursor_shift_are_measured_into_the_aim() -> None:
    # Stamps land a texel left and the cursor mapping sits a third of a
    # texel off the lattice - the live sign's behaviour.
    sign = SimulatedSign(
        256, 128, origin=(400.0, 300.2), pitch=(5.5, 5.5),
        cursor_shift=(1.8, -2.1), stamp_offset=(-1, 0),
    )
    canvas = ScreenRect(398, 299, 1412, 706)
    grid = _probe(sign, canvas)
    # With stamps landing a texel left of the cursor, the texture's last
    # column can only be reached from outside the calibrated rectangle - but
    # the column exists, and the count is the texture's true extent: the
    # quad edge proves the texel, and counting it is what lets a measured
    # grid snap onto the game's own texture table (1024 must read as 1024,
    # not as however many texels the frame and the cursor map left visible).
    # The painter clamps the unreachable column's clicks at paint time.
    assert (grid.columns, grid.rows) == (256, 128)
    assert abs(grid.pitch_x - 5.5) < 0.002
    assert grid.from_edges
    _assert_aim_lands(sign, grid)


def test_without_a_visible_quad_the_edge_stamps_count_the_texels() -> None:
    sign = SimulatedSign(128, 64, origin=(100.0, 100.0), pitch=(9.0, 9.0))
    canvas = ScreenRect(98, 101, 1154, 575)
    grid = _probe(sign, canvas, with_edges=False)
    assert (grid.columns, grid.rows) == (128, 64)
    # The extent comes from stamps at the edges, not from seeing the quad.
    assert grid.from_edges
    assert abs(grid.origin_x - 100.0) < 0.3


def test_a_sign_that_does_not_snap_is_refused() -> None:
    sign = SimulatedSign(200, 200, origin=(100.0, 100.0), pitch=(6.0, 6.0), snap=False)
    canvas = ScreenRect(100, 100, 1200, 1200)
    with pytest.raises(ValueError):
        _probe(sign, canvas, with_edges=False)


def test_staircase_reads_pitch_and_boundaries() -> None:
    pitch = 4.4
    cursor = list(range(0, 16))
    centres = [math.floor((c - 1.3) / pitch) * pitch + pitch / 2 + 0.1 for c in cursor]
    stair = fit_staircase(cursor, centres)
    assert abs(stair.coarse_pitch - pitch) < 0.01
    # Boundaries at 1.3, 5.7, 10.1, 14.5 bracketed to half a pixel.
    assert len(stair.jumps) == 4
    for jump, expected in zip(stair.jumps, (1.5, 5.5, 10.5, 14.5)):
        assert abs(jump - expected) <= 0.5


def test_ladder_reaches_the_far_side_in_a_few_rungs() -> None:
    offsets = ladder_offsets(4.4, 0.15, 300)
    assert offsets[-1] == 300
    assert len(offsets) <= 9
    assert all(b > a for a, b in zip(offsets, offsets[1:]))


def test_grid_model_round_trips_and_checks_against_the_canvas() -> None:
    grid = TexelGridModel(
        columns=320, rows=320, pitch_x=4.4, pitch_y=4.4, origin_x=286.0, origin_y=135.0,
        aim_origin_x=287.2, aim_origin_y=134.6, aim_pitch_x=4.39, aim_pitch_y=4.41,
    )
    assert TexelGridModel.from_dict(grid.to_dict()) == grid
    assert grid.agrees_with(ScreenRect(286, 135, 1412, 1410))
    assert not grid.agrees_with(ScreenRect(600, 135, 1412, 1410))
    rect = grid.registered_rect()
    assert (rect.left, rect.top) == (286.0, 135.0)
    assert abs(rect.width - 1408.0) < 1e-9


def test_a_cursor_lattice_unlike_the_rendered_one_is_measured_and_aimed() -> None:
    """Live, the cursor mapped over the visible quad (1294 px) while the texture
    was drawn 1299 px wide under the frame: pitches 4.044 against 4.060, more
    than a texel of drift across the sign.  One aim offset cannot paint that
    sign right; the measured cursor lattice can."""

    sign = SimulatedSign(
        320, 240,
        origin=(342.33, 178.45), pitch=(4.0602, 4.5133),
        cursor_pitch=(1294 / 320, 1078 / 240), cursor_shift=(6.67, 2.55),
        stamp_offset=(-1, 0),
    )
    canvas = ScreenRect(342, 177, 1299, 1085)
    grid = _probe(sign, canvas)
    assert abs(grid.pitch_x - 4.0602) < 0.002
    assert abs(grid.aim_pitch_x - 1294 / 320) < 0.004
    assert abs(grid.aim_pitch_y - 1078 / 240) < 0.004
    assert grid.rows == 240
    _assert_aim_lands(sign, grid)


def test_a_sheared_cursor_map_is_measured_and_aimed() -> None:
    """Live, the column boundaries sat three pixels further left at the
    bottom of the sign than at the top - a cursor ray-cast onto the sign in
    the world, against a canvas drawn flat - and a lattice measured in one
    band put a sixth of a test lattice's dots a texel over in the corner."""

    sign = SimulatedSign(
        320, 240,
        origin=(342.33, 178.45), pitch=(4.0602, 4.5133),
        cursor_pitch=(4.0546, 4.5134), cursor_shift=(6.9, -3.0),
        cursor_shear=(-0.0028, 0.0012),
    )
    canvas = ScreenRect(342, 177, 1299, 1085)
    grid = _probe(sign, canvas)
    assert (grid.columns, grid.rows) == (320, 240)
    # The shear summary shares its variance with the fitted twist; what is
    # painted uses the full map, which the aim check below holds to a texel.
    assert abs(grid.aim_shear_x - (-0.0028)) < 0.0012
    assert abs(grid.aim_shear_y - 0.0012) < 0.0012
    _assert_aim_lands(sign, grid)


class StraySign(SimulatedSign):
    """A sign where every Nth dab lands a texel short along one axis.

    Live, one staircase stamp landed a texel behind its neighbours along the
    axis being walked - the cursor had been within half a pixel of a texel
    boundary, and the game (rounding the cursor through a 1.25 DPI scale)
    put it on the other side.  The slip is along one axis at a time.
    """

    def __init__(self, *args, stray_every: int = 7, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.stray_every = stray_every

    def dab(self, x: float, y: float, color=(200, 30, 160)) -> None:
        if self.dabs % self.stray_every == self.stray_every - 1:
            if (self.dabs // self.stray_every) % 2 == 0:
                x -= self.pitch[0]
            else:
                y -= self.pitch[1]
        super().dab(x, y, color)


def test_a_stray_dab_cannot_miscount_the_ladder() -> None:
    """Live, one staircase stamp landed a whole texel back; a rung doing the
    same would have counted the sign a texel short, and did.  Three stamps
    per rung and the edges as a check make one stray dab harmless."""

    sign = StraySign(320, 240, origin=(345.0, 181.0), pitch=(4.04375, 4.49167), stray_every=7)
    canvas = ScreenRect(342, 177, 1299, 1085)
    grid = _probe(sign, canvas)
    assert (grid.columns, grid.rows) == (320, 240)
    assert abs(grid.pitch_x - 4.04375) < 0.002
    assert abs(grid.pitch_y - 4.49167) < 0.002
    assert abs(grid.origin_x - 345.0) < 0.3


def test_the_aim_audit_corrects_dpi_quantized_aims() -> None:
    """At 125% display scale the game reads the cursor in 1.25 px steps, so
    a smooth cursor map's rounded aim lands whole phase bands of columns one
    texel over - measured live as bands of misplaced detail and holes.  One
    dot per index shows which aims are wrong; whole-pixel nudges fix them."""

    sign = SimulatedSign(
        200, 100, origin=(100.0, 90.0), pitch=(1.77, 1.78), cursor_quantum=1.25
    )
    canvas = ScreenRect(99, 89, 356, 180)
    grid = TexelGridModel(
        columns=200, rows=100, pitch_x=1.77, pitch_y=1.78, origin_x=100.0, origin_y=90.0
    )

    colors = [(200, 30, 160), (30, 200, 60), (40, 90, 230), (240, 180, 20)]
    batches = {"count": 0}

    def stamp_batch(plan: GridProbePlan) -> np.ndarray:
        before = sign.capture(canvas)
        color = colors[batches["count"] % len(colors)]
        batches["count"] += 1
        for x, y in plan.points:
            sign.dab(math.floor(x + 0.5), math.floor(y + 0.5), color)
        after = sign.capture(canvas)
        return stamp_diff(before, after)

    def wrong_columns(model: TexelGridModel) -> int:
        wrong = 0
        for column in range(model.columns):
            x, y = model.cursor_point(column + 0.5, 50.5)
            landed = sign.landing_texel(math.floor(x + 0.5), math.floor(y + 0.5))
            if landed is None or landed[0] != column:
                wrong += 1
        return wrong

    def wrong_rows(model: TexelGridModel) -> int:
        wrong = 0
        for row in range(model.rows):
            x, y = model.cursor_point(100.5, row + 0.5)
            landed = sign.landing_texel(math.floor(x + 0.5), math.floor(y + 0.5))
            if landed is None or landed[1] != row:
                wrong += 1
        return wrong

    assert wrong_columns(grid) > 10  # the quantization does misplace phase bands
    audited = audit_cursor_map(grid, stamp_batch, canvas)
    assert wrong_columns(audited) == 0
    assert wrong_rows(audited) == 0


def _skew_the_ladder(monkeypatch, factor: float) -> None:
    """Make the ladder report a pitch ``factor`` off - what the live XXL probe
    did twice (978 and 906 texels counted on a 1024-wide sign)."""

    from dataclasses import replace

    from app import texel_grid

    real = texel_grid.refine_pitch

    def skewed(base, rungs, coarse):
        ladder = real(base, rungs, coarse)
        return replace(ladder, pitch=ladder.pitch * factor)

    monkeypatch.setattr(texel_grid, "refine_pitch", skewed)


def test_a_ladder_that_miscounts_is_re_placed_on_the_known_texture_size(monkeypatch, caplog) -> None:
    _skew_the_ladder(monkeypatch, 1.047)
    sign = SimulatedSign(320, 320, origin=(286.3, 135.7), pitch=(4.4125, 4.3906))
    canvas = ScreenRect(284, 134, 1417, 1409)
    with caplog.at_level("WARNING", logger="rust_painter.texel_grid"):
        grid = _probe(sign, canvas, known_size=(320, 320))
    assert (grid.columns, grid.rows) == (320, 320)
    assert abs(grid.pitch_x - 4.4125) < 0.01
    assert abs(grid.pitch_y - 4.3906) < 0.01
    assert abs(grid.origin_x - 286.3) < 1.0
    assert abs(grid.origin_y - 135.7) < 1.0
    assert "re-placing the lattice" in caplog.text
    _assert_aim_lands(sign, grid)


def test_a_catalog_size_too_far_from_the_measurement_is_not_forced(monkeypatch, caplog) -> None:
    _skew_the_ladder(monkeypatch, 1.047)
    sign = SimulatedSign(320, 320, origin=(286.3, 135.7), pitch=(4.4125, 4.3906))
    canvas = ScreenRect(284, 134, 1417, 1409)
    with caplog.at_level("WARNING", logger="rust_painter.texel_grid"):
        grid = _probe(sign, canvas, known_size=(160, 160))
    assert grid.columns != 160 and grid.rows != 160
    assert "too far apart to be the same sign" in caplog.text
    # ...unless the size came from the sign's own export, which cannot be wrong.
    sign = SimulatedSign(320, 320, origin=(286.3, 135.7), pitch=(4.4125, 4.3906))
    with caplog.at_level("WARNING", logger="rust_painter.texel_grid"):
        grid = _probe(sign, canvas, known_size=(320, 320), known_exact=True)
    assert (grid.columns, grid.rows) == (320, 320)
    _assert_aim_lands(sign, grid)


def test_an_honest_ladder_is_left_alone_by_a_known_size() -> None:
    sign = SimulatedSign(320, 320, origin=(286.3, 135.7), pitch=(4.4125, 4.3906))
    canvas = ScreenRect(284, 134, 1417, 1409)
    grid = _probe(sign, canvas, known_size=(320, 320))
    assert (grid.columns, grid.rows) == (320, 320)
    assert abs(grid.pitch_x - 4.4125) < 0.002
    _assert_aim_lands(sign, grid)


# --------------------------------------------------------- export anchoring


def _anchor_grid(columns: int, rows: int) -> "TexelGridModel":
    from app.texel_grid import TexelGridModel

    return TexelGridModel(
        columns=columns,
        rows=rows,
        pitch_x=1785 / columns,
        pitch_y=897 / rows,
        origin_x=100.0,
        origin_y=270.0,
    )


def test_export_anchor_places_a_right_count_by_its_offset_and_survives_drops() -> None:
    """Live (ornate XXL): the frame hides ten columns and twelve rows of the
    1024x512 texture, so grid texel (0, 0) is texture texel (10, 12)."""

    import numpy as np

    from app.texel_grid import anchor_dot_texels, fit_export_anchor

    dots = anchor_dot_texels(1000, 489, 60, 0)
    assert len(dots) == 60
    assert len({u for u, _v in dots}) == 60 and len({v for _u, v in dots}) == 60
    painted = np.zeros((512, 1024), dtype=bool)
    for u, v in dots[3:]:  # three presses the game dropped
        painted[v + 12, u + 10] = True
    painted[100, 100] = painted[200, 300] = True  # two stray texels
    anchor = fit_export_anchor(dots, painted, grid_columns=1000, grid_rows=489)
    assert anchor.exact and anchor.fitted and not anchor.stale
    assert (anchor.offset_x, anchor.offset_y) == (10, 12)
    assert anchor.matched == 57 and anchor.found == 59

    grid = _anchor_grid(1000, 489).anchored_to(1024, 512, 10, 12)
    assert grid.anchored and grid.texture_size == (1024, 512)
    from app.texel_grid import TexelGridModel

    assert TexelGridModel.from_dict(grid.to_dict()) == grid


def test_a_full_size_grid_offset_over_the_texture_edge_is_clipped_and_anchored() -> None:
    """Regression for the Light-Up XXL run of 2026-09-21.

    The measured grid and texture were both 1024x512, but the anchor placed
    grid row zero at texture row one.  Anchoring all 512 rows raised before
    export verification, so a five-hour job painted and repaired from the
    screen while 17,558 required texels stayed transparent.
    """

    from dataclasses import replace

    grid = _anchor_grid(1024, 512)
    grid = replace(
        grid,
        aim_map_x=(3.0, 0.5, 0.01, 0.0),
        aim_map_y=(4.0, 0.6, 0.02, 0.0),
        aim_nudge_x=tuple(float(i % 2) for i in range(1024)),
        aim_nudge_y=tuple(float(i % 3) for i in range(512)),
        aim_nudge_x_far=tuple(float(i % 2) for i in range(1024)),
        aim_nudge_y_far=tuple(float(i % 3) for i in range(512)),
    )

    clipped = grid.clipped_to_texture(1024, 512, 0, 1)

    assert clipped.anchored
    assert (clipped.columns, clipped.rows) == (1024, 511)
    assert clipped.texture_size == (1024, 512)
    assert (clipped.texture_offset_x, clipped.texture_offset_y) == (0, 1)
    assert clipped.origin_y == pytest.approx(grid.origin_y)
    assert clipped.aim_origin_y == pytest.approx(grid.aim_origin_y)
    assert clipped.aim_nudge_y == grid.aim_nudge_y[:511]
    assert clipped.aim_nudge_y_far == grid.aim_nudge_y_far[:511]
    # No low-side indices were removed, so the inverse maps retain their
    # index-zero intercepts.
    assert clipped.aim_map_x == grid.aim_map_x
    assert clipped.aim_map_y == grid.aim_map_y

    # The mirror image: an offset of -1 drops old row zero and shifts every
    # screen/index mapping so new row zero still aims at old row one.
    low = grid.clipped_to_texture(1024, 512, 0, -1)
    assert (low.rows, low.texture_offset_y) == (511, 0)
    assert low.origin_y == pytest.approx(grid.origin_y + grid.pitch_y)
    assert low.aim_origin_y == pytest.approx(grid.aim_origin_y + grid.aim_pitch_y)
    assert low.aim_map_y[0] == pytest.approx(grid.aim_map_y[0] - 1.0)
    assert low.aim_nudge_y == grid.aim_nudge_y[1:]


def test_export_anchor_tells_a_lagging_export_from_a_miscounted_grid() -> None:
    import numpy as np

    from app.texel_grid import anchor_dot_texels, fit_export_anchor

    dots = anchor_dot_texels(1000, 489, 60, 1)
    previous = anchor_dot_texels(1000, 489, 60, 0)
    # Too few dots yet: not caught up, nothing to place by.
    painted = np.zeros((512, 1024), dtype=bool)
    for u, v in dots[:20]:
        painted[v + 12, u + 10] = True
    anchor = fit_export_anchor(dots, painted, grid_columns=1000, grid_rows=489)
    assert not anchor.exact and not anchor.fitted and anchor.found == 20
    # The batch before, whole: stale.
    painted = np.zeros((512, 1024), dtype=bool)
    for u, v in previous:
        painted[v + 12, u + 10] = True
    anchor = fit_export_anchor(
        dots, painted, grid_columns=1000, grid_rows=489, previous_dots=previous
    )
    assert anchor.stale and not anchor.exact


def test_export_anchor_recounts_a_grid_squeezed_onto_the_visible_sign() -> None:
    """Live (ornate XXL, 2026-09-07): the texture's 1024x512 was forced onto
    the visible 1000x489 texels, so dots aimed by the grid landed 0.977 and
    0.955 texture texels apart per grid texel.  The fit says so, the grid is
    laid again on the export's count, and a fresh batch then comes out exact."""

    import numpy as np
    from types import SimpleNamespace

    from app.texel_grid import anchor_dot_texels, fit_export_anchor

    canvas = SimpleNamespace(left=100, top=270, width=1785, height=897)

    def land(x: float, y: float) -> tuple[int, int]:
        return (
            int(np.floor(10 + (x - 100) * 1000 / 1785)),
            int(np.floor(12 + (y - 270) * 489 / 897)),
        )

    grid = _anchor_grid(1024, 512)
    dots = anchor_dot_texels(grid.columns, grid.rows, 60, 0)
    painted = np.zeros((512, 1024), dtype=bool)
    for u, v in dots:
        tu, tv = land(*grid.aim_pixel(u, v))
        painted[tv, tu] = True
    anchor = fit_export_anchor(dots, painted, grid_columns=grid.columns, grid_rows=grid.rows)
    assert anchor.fitted and not anchor.exact and not anchor.stale
    assert anchor.slope_x == pytest.approx(1000 / 1024, abs=0.001)
    assert anchor.slope_y == pytest.approx(489 / 512, abs=0.001)

    recount = grid.reindexed(
        axis="x", intercept=anchor.intercept_x, slope=anchor.slope_x, canvas=canvas, texture_count=1024
    ).reindexed(
        axis="y", intercept=anchor.intercept_y, slope=anchor.slope_y, canvas=canvas, texture_count=512
    )
    assert (recount.columns, recount.rows) == (1000, 489)
    assert (recount.texture_offset_x, recount.texture_offset_y) == (10, 12)
    assert recount.anchored
    assert recount.pitch_x == pytest.approx(1.785, abs=0.002)
    assert recount.pitch_y == pytest.approx(897 / 489, abs=0.002)

    again = anchor_dot_texels(recount.columns, recount.rows, 60, 1)
    painted = np.zeros((512, 1024), dtype=bool)
    for u, v in again:
        tu, tv = land(*recount.aim_pixel(u, v))
        painted[tv, tu] = True
    anchor = fit_export_anchor(again, painted, grid_columns=recount.columns, grid_rows=recount.rows)
    assert anchor.exact and anchor.matched == 60
    assert (anchor.offset_x, anchor.offset_y) == (10, 12)


def test_a_short_self_consistent_count_is_a_hidden_band_not_a_miscount() -> None:
    """The ladder read 999 columns of 1.783 px where the texture has 1024; the
    staircase's coarse pitch agreed, so the count stands (the frame hides the
    rest) instead of the texture's count being squeezed onto the sign."""

    from app.texel_grid import _HIDDEN_BAND_PITCH_TOLERANCE, _KNOWN_COUNT_TOLERANCE

    assert abs(1.7830 / 1.824 - 1.0) <= _HIDDEN_BAND_PITCH_TOLERANCE
    assert abs(1.963 / 1.82 - 1.0) > _HIDDEN_BAND_PITCH_TOLERANCE  # a rung miscounted at the foot
    assert 999 >= (1.0 - _KNOWN_COUNT_TOLERANCE) * 1024


def test_a_two_pixel_stamp_is_one_stamp_even_when_the_scout_read_one_pixel() -> None:
    """Live on the XXL (1.75 px texels) the scout stamp measured 1 px, the
    extent limit became 1.6 px, and 86 of 98 staircase stamps that had all
    landed were discarded for spanning two screen pixels."""

    from app.texel_grid import locate_stamps, stamp_extent_limit

    diff = np.zeros((20, 20), dtype=np.float32)
    diff[9:11, 9:11] = 120.0  # a texel straddling the pixel lattice
    limit = stamp_extent_limit(1.0)
    assert limit >= 2.0
    found = locate_stamps(diff, [(10.0, 10.0)], 3.0, max_extent=limit)
    assert found[0] is not None
    assert found[0] == pytest.approx((10.0, 10.0), abs=0.01)
    # Two stamps a spacing apart in one window are still told apart.
    diff[9:11, 16:18] = 120.0
    assert locate_stamps(diff, [(13.0, 10.0)], 5.0, max_extent=limit)[0] is None
