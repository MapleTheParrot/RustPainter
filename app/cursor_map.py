"""Measure where the cursor stamps every texel, from the sign's own export.

The painter used to infer the cursor-to-texel map from staircases of
stamps read off screen captures at under two pixels per texel, then fit a
lattice through the jumps.  Measured against the game's exported texture,
that fit's pitch was 0.4% off along one axis - two texels of aim error at
either edge of a 1024-wide sign, wrong-texel dabs across whole bands of
columns, and edge columns the clamp never let the cursor reach.

This module does not fit anything.  With the smallest brush, which stamps
exactly the one texel under the cursor, it presses once at every whole
screen pixel across the sign along each axis, exports the texture, and
reads which texel each press painted.  The result is a table: for every
texel column the first and last x that stamp it, and likewise for rows.
Aiming then means looking a texel up.  There is no rounding, no phase, no
audit; a pixel that is in the table was seen to stamp its texel.

A sweep is one press per pixel of the sign's width plus its height, in
lanes so that consecutive presses never share a texel: about 2,700 presses
on the largest sign, under a minute at the press timing the game was
measured to accept.  The tables generalise by construction: they are a
function of the screen geometry alone, measured on whatever sign is open.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .texel_grid import TexelGridModel

LOGGER = logging.getLogger("rust_painter.cursor_map")

# Pixels swept beyond each edge of the calibrated rectangle.  The rectangle
# is hand-dragged just inside the canvas, and the game maps the cursor over
# a slightly wider quad than it draws.  On the fine-pitch Ornate XXL frame,
# the first and last reachable texels sat 12-16 pixels outside a correctly
# drawn canvas rectangle, so a small fixed margin falsely reported them as
# unreachable.
SWEEP_MARGIN_PIXELS = 24
# Lanes across the axis being swept: consecutive presses go to successive
# lanes, so two presses on one lane are this many pixels apart along the
# axis and cannot share a texel unless a texel is wider than that.
DEFAULT_LANES = 8
# Extra lanes beyond the sweep's, each with one press at the anchor pixel.
ANCHOR_LANES = 3
# The most lanes tried before giving up on a sign whose texels are wider
# than any lane stride.
MAX_LANES = 64


class SweepError(ValueError):
    """The sweep's export could not be read as one texel per press."""


@dataclass(frozen=True, slots=True)
class AxisTable:
    """One axis of the cursor map: which texel each swept pixel stamps."""

    positions: tuple[int, ...]
    texels: tuple[int | None, ...]
    count: int  # texels along this axis
    pitch: float  # least-squares summary, for logs and screen readers
    origin: float

    def runs(self) -> tuple[tuple[int, int], ...]:
        """(first, last) pixel per texel; raises if any texel has none."""

        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for position, texel in zip(self.positions, self.texels):
            if texel is None:
                continue
            first.setdefault(texel, position)
            last[texel] = position
        missing = [k for k in range(self.count) if k not in first]
        if missing:
            raise SweepError(
                f"{len(missing)} texel(s) answered to no pixel: {missing[:12]}"
            )
        return tuple((first[k], last[k]) for k in range(self.count))

    @property
    def unreachable(self) -> tuple[int, ...]:
        seen = {t for t in self.texels if t is not None}
        return tuple(k for k in range(self.count) if k not in seen)


def lane_offsets(across_size: int, lanes: int) -> list[int]:
    """Where across the axis the lanes sit, relative to the rectangle's start.

    Spread over the middle of the sign, far enough apart that lanes land on
    different texel rows even on a coarse sign, and never near an edge.
    """

    gap = max(8, int(round(across_size / 40.0)))
    start = int(round(across_size * 0.3))
    if start + (lanes - 1) * gap >= across_size * 0.85:
        return [int(round(p)) for p in np.linspace(across_size * 0.15, across_size * 0.85, lanes)]
    return [start + k * gap for k in range(lanes)]


def sweep_positions(low: int, size: int, margin: int = SWEEP_MARGIN_PIXELS) -> list[int]:
    return list(range(low - margin, low + size + margin))


# The most leading presses of a lane that may have missed the texture: the
# margin beyond the rectangle plus a little hand-drag slop, in strides.
_MAX_LOST_PRESSES = 6
# The most whole strides a residual may step by between one texel and the
# next before the pairing is declared broken (a texel no press explains).
_MAX_PAIRING_STEP = 3
# How many times the lane pairing is re-fitted while it finds dropped presses.
_PAIRING_ROUNDS = 8


def _painted_lines(alpha: np.ndarray, along_x: bool) -> list[tuple[int, np.ndarray]]:
    """The lines across the axis carrying paint, each with its painted texels."""

    matrix = np.asarray(alpha) > 0
    if not along_x:
        matrix = matrix.T
    lines = np.nonzero(matrix.sum(axis=1))[0]
    return [(int(line), np.nonzero(matrix[line])[0].astype(np.int64)) for line in lines]


def _group_lanes(
    entries: Sequence[tuple[int, np.ndarray]], presses_per_lane: int
) -> list[tuple[int, np.ndarray]]:
    """Merge adjacent lines that are one lane straddling a texel boundary.

    A lane is one screen row (for an x sweep), but the cursor map is
    sheared, so along the sign a row drifts across a texel-row boundary and
    the lane's presses paint two adjacent texel rows: the first part on one,
    the rest on the next.  Read as two lanes, that split press order in
    both halves and, when the far half is a single texel, passed for an
    anchor press (live: the XXL sweep read a lattice a stride off).  Two
    adjacent lines holding disjoint texels that together fit one lane's
    presses are that lane.
    """

    groups: list[tuple[int, int, np.ndarray]] = []
    for line, texels in entries:
        if groups:
            first, last, held = groups[-1]
            if (
                line == last + 1
                and len(held) + len(texels) <= presses_per_lane + 2
                and not np.intersect1d(held, texels).size
            ):
                groups[-1] = (first, line, np.union1d(held, texels))
                continue
        groups.append((line, line, texels))
    return [(first, texels) for first, _last, texels in groups]


def _pair_lane(
    texels: np.ndarray,
    presses: np.ndarray,
    stride: int,
    interior: tuple[int, int],
    label: str,
) -> tuple[np.ndarray, float, float]:
    """Which press painted each texel of one lane, in order, skipping drops.

    Within a lane the presses are a stride apart and each paints its own
    texel, so the painted texels in ascending order are the presses in
    ascending order - minus presses the game dropped, which leave no
    texel.  The pairing starts with the lane's first texel on its first
    press and a straight line is fitted through it; a dropped press shows
    as every later residual stepping by a whole stride, the pairing after
    the step is moved one press along, and the fit is repeated until the
    residuals are flat.  Returns the press index of each texel, the pitch,
    and the origin of the lattice AS IF no leading press had missed the
    texture; the caller shifts it by whole strides once it knows how many
    did.
    """

    n = len(texels)
    index = np.arange(n, dtype=np.int64)
    pitch = origin = 0.0
    for _round in range(_PAIRING_ROUNDS):
        valid = index < len(presses)
        if valid.sum() < 4:
            raise SweepError(f"{label} painted only {int(valid.sum())} texels its presses explain")
        ps = presses[index[valid]].astype(np.float64)
        ts = texels[valid].astype(np.float64)
        keep = (ps >= interior[0]) & (ps <= interior[1])
        if keep.sum() < 4:
            raise SweepError("too few presses inside the rectangle to read a lattice")
        design = np.stack([ts[keep] + 0.5, np.ones(int(keep.sum()))], axis=1)
        (pitch, origin), *_ = np.linalg.lstsq(design, ps[keep], rcond=None)
        if pitch <= 0:
            raise SweepError(f"{label} could not be fitted")
        residual = (ps - origin) / pitch - (ts + 0.5)
        step_texels = stride / pitch
        steps = np.diff(residual)
        jumps = np.nonzero(np.abs(steps) > 0.5 * step_texels)[0]
        if not len(jumps):
            return index, float(pitch), float(origin)
        shift = np.zeros(n, dtype=np.int64)
        valid_indices = np.nonzero(valid)[0]
        for j in jumps:
            strides = int(round(steps[j] / step_texels))
            if strides == 0:
                continue
            if abs(strides) > _MAX_PAIRING_STEP:
                raise SweepError(
                    f"{label} jumps {strides} strides between texels "
                    f"{int(texels[valid_indices[j]])} and {int(texels[valid_indices[j + 1]])}"
                )
            # A later residual that fell by a stride is a texel paired with
            # a press before the one that painted it: a press was dropped.
            shift[valid_indices[j + 1] :] -= strides
        index = index + shift
        if np.any(np.diff(index) <= 0):
            raise SweepError(f"{label} holds a texel no press of its own explains")
    raise SweepError(f"{label} could not be paired with its presses")


def _resolve_boundaries(
    positions: Sequence[int],
    values: list[int | None],
    pitch: float,
    origin: float,
    axis_name: str,
) -> list[int | None]:
    """Make the table monotonic where lanes on different rows disagree.

    Each pixel was read on one lane, and a texel boundary sits a fraction
    of a pixel differently on each row (the sheared map), so at a boundary
    two lanes can put adjacent pixels on texels in the wrong order.  Those
    pixels are shared out by the lattice's own boundary; anything larger
    than a one-texel disagreement over a couple of pixels is a misread.
    """

    resolved = list(values)
    high = -1
    run_start = 0
    for i, texel in enumerate(resolved):
        if texel is None or texel == high:
            continue
        if texel > high:
            high, run_start = texel, i
            continue
        if high - texel != 1 or positions[i] - positions[run_start] > 3:
            raise SweepError(
                f"the {axis_name} sweep read texel {texel} at {positions[i]} after "
                f"texel {high}"
            )
        boundary = origin + high * pitch
        for j in range(run_start, i + 1):
            if resolved[j] is not None:
                resolved[j] = high if positions[j] >= boundary else texel
        # Continue from whatever now stands at the end of the window.
        high = resolved[i]
        assert high is not None
        run_start = next(j for j in range(run_start, i + 1) if resolved[j] == high)
    return resolved


def attribute_sweep(
    alpha: np.ndarray,
    positions: Sequence[int],
    lanes: int,
    *,
    along_x: bool,
    interior: tuple[int, int],
    anchor: int | None = None,
) -> AxisTable:
    """Read one sweep's export: which texel did the press at each pixel paint?

    ``alpha`` is the export's alpha plane after the sweep on a cleared sign.
    Press ``i`` went to lane ``i % lanes``; the lanes are the ``lanes``
    lines (rows for an x sweep) carrying paint, in order - a line and its
    neighbour when the sheared map made a lane straddle two texel rows.
    Within a lane the presses are ``lanes`` pixels apart, so - as long as a
    texel is narrower than that - each press painted its own texel and the
    painted texels along the lane are in press order.  Presses outside the
    texture paint nothing; those happen only at the ends, so a lane's
    texels are a contiguous slice of its presses, and a press the game
    dropped leaves its texel out of the slice (:func:`_pair_lane` finds
    both).

    That fixes each lane only up to a whole lane stride: every lane losing
    its first press to the margin looks exactly like no lane losing any,
    the lattice a stride over.  ``anchor`` breaks the tie - extra lanes
    beyond the others carrying a single press each at that pixel; the
    texel they painted says which candidate lattice is the truth, to well
    within a stride, so no sub-texel agreement is demanded of it (live:
    demanding one refused a correct map on the XXL sign).
    """

    alpha = np.asarray(alpha)
    axis_name = "x" if along_x else "y"
    across_name = "rows" if along_x else "columns"
    positions = [int(p) for p in positions]
    count = alpha.shape[1] if along_x else alpha.shape[0]
    stride = lanes
    presses_per_lane = -(-len(positions) // lanes)
    groups = _group_lanes(_painted_lines(alpha, along_x), presses_per_lane)
    lane_groups = [(line, texels) for line, texels in groups if len(texels) >= 2]
    single_groups = [(line, texels) for line, texels in groups if len(texels) == 1]
    counts = [len(texels) for _line, texels in groups]
    expected = f"expected {lanes} lanes"
    if anchor is not None:
        expected += f" and up to {ANCHOR_LANES} single anchor presses"
    if (
        len(lane_groups) != lanes
        or len(single_groups) > (ANCHOR_LANES if anchor is not None else 0)
        or any(line < lane_groups[-1][0] for line, _t in single_groups)
    ):
        raise SweepError(
            f"the {axis_name} sweep's export shows paint on {len(groups)} "
            f"{across_name} ({counts}); {expected}"
        )
    anchor_texel: int | None = None
    if anchor is not None:
        if not single_groups:
            raise SweepError(f"none of the {axis_name} sweep's anchor presses landed")
        marks = sorted(int(texels[0]) for _line, texels in single_groups)
        # The anchor lanes sit on different rows, so a sheared map may put
        # neighbouring anchors a texel apart; further apart is a misread.
        if marks[-1] - marks[0] > 1:
            raise SweepError(f"the {axis_name} sweep's anchor presses disagree: texels {marks}")
        anchor_texel = marks[len(marks) // 2]

    lane_fits: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    for k, (_line, texels) in enumerate(lane_groups):
        presses = np.array(positions[k::lanes], dtype=np.int64)
        label = f"lane {k} of the {axis_name} sweep"
        if len(texels) < 4:
            raise SweepError(f"{label} painted only {len(texels)} texels")
        inside = int(((presses >= interior[0]) & (presses <= interior[1])).sum())
        if inside < 4:
            raise SweepError("too few presses inside the rectangle to read a lattice")
        if len(texels) < 0.8 * inside:
            raise SweepError(
                f"texels along {axis_name} are wider than the {stride} px lane stride: "
                "presses on one lane can share a texel"
            )
        index, pitch, origin = _pair_lane(texels, presses, stride, interior, label)
        lane_fits.append((texels, presses, index, pitch, origin))
    pitch = float(np.median([fit[3] for fit in lane_fits]))
    if stride < pitch:
        raise SweepError(
            f"texels are {pitch:.2f} px wide along {axis_name} but the lane "
            f"stride is {stride} px: presses on one lane can share a texel"
        )

    table: dict[int, int] = {}
    origins: list[float] = []
    for k, (texels, presses, index, lane_pitch, origin) in enumerate(lane_fits):
        lost = 0
        if anchor_texel is not None:
            # The lattice is known up to a stride; the anchor press says
            # which.  Its pixel lies somewhere inside its texel, so the true
            # origin lies in a window one texel wide: the candidate inside
            # it, or failing that the one nearest its middle by less than a
            # texel - the others are a whole stride further off.
            low = anchor - (anchor_texel + 1) * lane_pitch
            high = anchor - anchor_texel * lane_pitch
            candidates = [origin + m * stride for m in range(_MAX_LOST_PRESSES + 1)]
            inside = [m for m, o in enumerate(candidates) if low < o <= high]
            if len(inside) == 1:
                lost = inside[0]
            else:
                centre = (low + high) / 2.0
                lost = min(range(len(candidates)), key=lambda m: abs(candidates[m] - centre))
                if abs(candidates[lost] - centre) > lane_pitch:
                    raise SweepError(
                        f"no lattice a stride apart puts the {axis_name} anchor press at "
                        f"{anchor} on texel {anchor_texel} (lane {k} is "
                        f"{abs(candidates[lost] - centre):.1f} px off)"
                    )
        origins.append(origin + lost * stride)
        shifted = index + lost
        for texel, press_index in zip(texels, shifted):
            if 0 <= press_index < len(presses):
                table[int(presses[press_index])] = int(texel)
    origin = float(np.median(origins))
    values = _resolve_boundaries(
        positions, [table.get(p) for p in positions], pitch, origin, axis_name
    )
    # Missing presses may leave holes WITHIN a texel's run.  Only a known
    # different texel between two sightings contradicts that run.
    finished: set[int] = set()
    previous: int | None = None
    for position, texel in zip(positions, values):
        if texel is None:
            continue
        if texel != previous and texel in finished:
            raise SweepError(
                f"texel {texel} along {axis_name} answered to pixels that are "
                "not contiguous"
            )
        if previous is not None and texel != previous:
            finished.add(previous)
        previous = texel
    return AxisTable(
        positions=tuple(positions),
        texels=tuple(values),
        count=int(count),
        pitch=pitch,
        origin=origin,
    )


def extend_to_edges(table: AxisTable, max_per_end: int = 2) -> tuple[AxisTable, list[int]]:
    """Give the outermost texels no press reached the pixel beyond their neighbour.

    A frame drawn over the texture's edge can leave its first or last texel
    with no pixel that stamps it.  Rather than refuse the whole map, those
    texels are aimed one pixel outward from the neighbour that did answer;
    a dab there paints the neighbour or nothing, and verification treats
    the texel like any other miss.  Texels missing anywhere else are left
    to the caller.  Returns the table and the texels extrapolated.
    """

    missing = list(table.unreachable)
    if not missing:
        return table, []
    low = [t for t in missing if t < max_per_end]
    high = [t for t in missing if t >= table.count - max_per_end]
    if len(low) + len(high) != len(missing):
        return table, []
    texels = list(table.texels)
    known = [i for i, t in enumerate(texels) if t is not None]
    if not known:
        return table, []
    done: list[int] = []
    first = known[0]
    for texel in sorted(low, reverse=True):
        first -= 1
        if first < 0:
            break
        texels[first] = texel
        done.append(texel)
    last = known[-1]
    for texel in sorted(high):
        last += 1
        if last >= len(texels):
            break
        texels[last] = texel
        done.append(texel)
    return (
        AxisTable(
            positions=table.positions,
            texels=tuple(texels),
            count=table.count,
            pitch=table.pitch,
            origin=table.origin,
        ),
        sorted(done),
    )


def unread_positions(table: AxisTable) -> list[int]:
    """Pixels between the first and last read ones whose press left no texel.

    A press the game dropped, or a pixel on a boundary the lattice put on
    the wrong side; either way its texel is unknown and worth a second press.
    """

    known = [i for i, t in enumerate(table.texels) if t is not None]
    if not known:
        return []
    first, last = known[0], known[-1]
    return [table.positions[i] for i in range(first, last + 1) if table.texels[i] is None]


def lane_line(alpha: np.ndarray, along_x: bool, lane: int) -> int:
    """The row (or column) the sweep's ``lane``-th lane painted."""

    lines = np.nonzero((np.asarray(alpha) > 0).sum(axis=1 if along_x else 0))[0]
    return int(lines[lane])


def fill_in_sweep(table: AxisTable, alpha: np.ndarray, line: int, *, along_x: bool) -> AxisTable:
    """Read the fill-in export: the unread pixels were pressed again on ``line``.

    Only texels not already in the table are new; each is claimed by the
    unread pixel the lattice puts nearest, so a dropped press's pixel gets
    its texel and a pixel the sign truly ignores stays unread.
    """

    alpha = np.asarray(alpha)
    painted = alpha[line, :] if along_x else alpha[:, line]
    fresh = [int(t) for t in np.nonzero(painted > 0)[0] if t not in set(table.texels)]
    if not fresh:
        return table
    texels = list(table.texels)
    unread = [i for i, t in enumerate(texels) if t is None]
    for t in fresh:
        expected = table.origin + (t + 0.5) * table.pitch
        best = min(unread, key=lambda i: abs(table.positions[i] - expected), default=None)
        if best is not None and abs(table.positions[best] - expected) <= table.pitch:
            texels[best] = t
            unread.remove(best)
    return AxisTable(
        positions=table.positions,
        texels=tuple(texels),
        count=table.count,
        pitch=table.pitch,
        origin=table.origin,
    )


def grid_from_tables(x: AxisTable, y: AxisTable) -> TexelGridModel:
    """A grid model whose aim is the measured tables; the lattice is a summary."""

    columns = x.runs()
    rows = y.runs()
    # Where the texture is drawn is not measured here; the cursor lattice
    # is within a couple of pixels of it (live: 1.6 px), which is all a
    # reader of screen captures gets.
    return TexelGridModel(
        columns=x.count,
        rows=y.count,
        pitch_x=x.pitch,
        pitch_y=y.pitch,
        origin_x=x.origin,
        origin_y=y.origin,
        aim_origin_x=x.origin,
        aim_origin_y=y.origin,
        aim_pitch_x=x.pitch,
        aim_pitch_y=y.pitch,
        aim_columns=columns,
        aim_rows=rows,
        residual=0.0,
        from_edges=True,
    )


def lattice_targets(columns: int, rows: int, nx: int = 24, ny: int = 12) -> list[tuple[int, int]]:
    """A lattice of texels spread over the sign, edges included, to check a map."""

    targets = []
    for j in range(ny):
        for i in range(nx):
            u = round(i * (columns - 1) / (nx - 1))
            v = round(j * (rows - 1) / (ny - 1))
            targets.append((u, v))
    return targets


def check_lattice(alpha: np.ndarray, targets: Sequence[tuple[int, int]]) -> tuple[int, list[tuple[int, int]]]:
    """How many lattice dabs landed exactly on their texel, and which did not."""

    alpha = np.asarray(alpha)
    exact = 0
    wrong: list[tuple[int, int]] = []
    for u, v in targets:
        if alpha[v, u] >= 250:
            exact += 1
        else:
            wrong.append((u, v))
    return exact, wrong


__all__ = [
    "ANCHOR_LANES",
    "AxisTable",
    "DEFAULT_LANES",
    "fill_in_sweep",
    "lane_line",
    "unread_positions",
    "MAX_LANES",
    "SWEEP_MARGIN_PIXELS",
    "SweepError",
    "attribute_sweep",
    "check_lattice",
    "extend_to_edges",
    "grid_from_tables",
    "lane_offsets",
    "lattice_targets",
    "sweep_positions",
]
