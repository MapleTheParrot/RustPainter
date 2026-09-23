"""Lay any plan out on the sign's own texels, one row of texels per stroke.

The one stamp the game was measured to make exactly is the smallest brush:
a press paints the single texel under the cursor, a drag paints the texel
centres its path crosses, whatever the screen resolution.  Every wider
brush has a soft rim whose partial coverage depends on where inside a
texel the cursor sits - a sub-pixel the cursor cannot be placed to at
under two screen pixels per texel - and that rim is exactly the one-texel
strip of half-transparent canvas a finished sign showed along every band.
Live on a 1024x512 sign painted from a 512x257 plan with three- and
five-cell bands (2026-09-07), the game's own export showed 6,800 texels
never touched and 8,000 more only half covered, in streaks along every
band seam, after three screen-read touch-up passes.

So a plan is executed at texel resolution with that one brush, whatever
resolution it was drawn at.  Every texel takes the colour of the cell its
centre falls in - the cell's *final* colour, after every band and detail
stroke the planners layered on it - and each run of same-coloured texels
along a row becomes one stroke.  Nothing is overpainted: a texel is
painted once, so a coarse plan's bands cost no more strokes than its
picture has runs.  Colour order is kept.  Nothing is estimated about
coverage: the strokes ARE the texels.

A plan finer than the sign (planned for a texture the frame turned out to
hide part of) is resampled the same way: the cells whose centres share a
texel yield to the one the texel's centre falls in, and no texel is
painted twice.
"""

from __future__ import annotations

import numpy as np

from .models import ColorGroup, PaintPlan, Stroke


def cell_span(index: int, cells: int, texels: int) -> tuple[int, int]:
    """The texels whose centres fall in one cell along an axis, inclusive.

    ``cells`` logical cells share ``texels`` texels.  Texel ``t`` belongs to
    the cell its centre lies in, ``floor((t + 0.5) * cells / texels)``, so
    neighbouring cells tile the texels exactly with none shared and none
    left over.  When there are more cells than texels some cells own no
    texel at all, and the span comes back empty (``start > end``).
    """

    if cells <= 0 or texels <= 0:
        raise ValueError("Cells and texels must be positive")
    # t >= index * texels / cells - 0.5  <=>  2t >= (2 * index * texels - cells) / cells
    numerator = 2 * index * texels - cells
    start = -((-numerator) // (2 * cells))
    numerator_next = 2 * (index + 1) * texels - cells
    end = -((-numerator_next) // (2 * cells)) - 1
    return max(0, start), min(texels - 1, end)


def band_rows(stroke: Stroke, diameter: int, height: int) -> tuple[int, int]:
    """The rows (cells) a stroke of a ``diameter``-cell brush covers, inclusive."""

    radius = (max(1, diameter) - 1) // 2
    top = min(stroke.start_y, stroke.end_y) - radius
    bottom = max(stroke.start_y, stroke.end_y) + radius
    return max(0, top), min(height - 1, bottom)


def is_native(plan: PaintPlan, columns: int, rows: int) -> bool:
    """Whether a plan already is one texel per cell with the smallest brush."""

    return (plan.width, plan.height) == (columns, rows) and all(
        group.brush_diameter <= 1 for group in plan.color_groups
    )


def _cell_owners(plan: PaintPlan) -> tuple[np.ndarray, np.ndarray]:
    """Replay the plan: which stroke last painted every cell, and each stroke's group.

    Returns ``(owner, group_of)``: ``owner`` holds the plan-wide index of the
    stroke that gave a cell its final colour (``-1`` where nothing reaches)
    and ``group_of[k]`` the colour group stroke ``k`` belongs to.  Coverage
    follows :func:`app.verification.plan_layers` exactly - a band brush
    widens a stroke's rows, and a stroke's bounding box is what it paints -
    so the texels laid out here are the ones the verifier later expects.
    """

    owner = np.full((plan.height, plan.width), -1, dtype=np.int32)
    group_of: list[int] = []
    index = 0
    for group_index, group in enumerate(plan.color_groups):
        for stroke in group.strokes:
            top, bottom = band_rows(stroke, group.brush_diameter, plan.height)
            x0 = max(0, min(stroke.start_x, stroke.end_x))
            x1 = min(plan.width - 1, max(stroke.start_x, stroke.end_x))
            if top <= bottom and x0 <= x1:
                owner[top : bottom + 1, x0 : x1 + 1] = index
            group_of.append(group_index)
            index += 1
    return owner, np.asarray(group_of, dtype=np.int32)


def _texel_cells(cells: int, texels: int) -> np.ndarray:
    """For every texel along an axis, the cell its centre falls in."""

    t = np.arange(texels, dtype=np.int64)
    return ((2 * t + 1) * cells) // (2 * texels)


def nativize_with_origins(
    plan: PaintPlan, columns: int, rows: int, *, single_coat: bool = False
) -> tuple[PaintPlan, tuple[int, ...]]:
    """The same painting as texel-row strokes, and each stroke's source.

    Every texel of the ``columns`` x ``rows`` sign takes the final colour of
    the cell its centre falls in, and each row's runs of one colour become
    strokes with the one-texel brush, grouped by colour in the plan's colour
    order.  The second value gives, for every native stroke, the index (in
    plan order) of the original stroke that last painted its texels, in
    non-decreasing order, so a job's progress and a resumed job's place can
    keep referring to the plan the user was shown.

    ``single_coat`` also rebuilds already-native plans, discarding every
    earlier visit to a texel so translucent paint has no hidden underpaint.
    """

    if is_native(plan, columns, rows) and not single_coat:
        return plan, tuple(range(plan.stroke_count))
    if plan.width <= 0 or plan.height <= 0 or columns <= 0 or rows <= 0:
        raise ValueError("Plan and sign dimensions must be positive")
    owner, group_of = _cell_owners(plan)
    col_cell = _texel_cells(plan.width, columns)
    row_cell = _texel_cells(plan.height, rows)
    owner_t = owner[row_cell[:, None], col_cell[None, :]]
    group_t = np.where(owner_t >= 0, group_of[np.maximum(owner_t, 0)], -1)
    groups: list[ColorGroup] = []
    origins: list[int] = []
    painted = 0
    for group_index, group in enumerate(plan.color_groups):
        mask = group_t == group_index
        runs: list[tuple[int, int, int, int]] = []  # origin, row, first, last
        for v in np.flatnonzero(mask.any(axis=1)):
            row = mask[v]
            padded = np.concatenate(([False], row, [False]))
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            starts, ends = edges[0::2], edges[1::2] - 1
            for first, last in zip(starts.tolist(), ends.tolist()):
                origin = int(owner_t[v, first : last + 1].max())
                runs.append((origin, int(v), first, last))
        runs.sort()
        strokes: list[Stroke] = []
        covered = 0
        for origin, v, first, last in runs:
            if v % 2:
                strokes.append(Stroke(last, v, first, v))
            else:
                strokes.append(Stroke(first, v, last, v))
            covered += last - first + 1
            origins.append(origin)
        painted += covered
        groups.append(
            ColorGroup(
                color=group.color,
                strokes=tuple(strokes),
                pixel_count=covered,
                brush_diameter=1,
            )
        )
    native = PaintPlan(
        width=columns,
        height=rows,
        color_groups=tuple(groups),
        unpainted_pixels=int(columns * rows - painted),
    )
    return native, tuple(origins)


def nativize_plan(plan: PaintPlan, columns: int, rows: int) -> PaintPlan:
    """The same painting as texel-row strokes on a ``columns`` x ``rows`` sign."""

    return nativize_with_origins(plan, columns, rows)[0]


def stroke_index_map(plan: PaintPlan, native: PaintPlan) -> list[int]:
    """For each native stroke, the index of the original stroke it came from."""

    if native is plan:
        return list(range(plan.stroke_count))
    rebuilt, origins = nativize_with_origins(plan, native.width, native.height)
    if rebuilt.stroke_count != native.stroke_count:
        raise ValueError("The native plan was not laid out from this plan")
    return list(origins)


def omit_unreachable_texels(
    plan: PaintPlan,
    columns: set[int] | frozenset[int],
    rows: set[int] | frozenset[int],
) -> tuple[PaintPlan, tuple[int, ...]]:
    """Remove texels the painting UI proved it cannot address.

    ``plan`` must already be native.  Runs are trimmed or split around blocked
    columns, and blocked rows are removed.  The returned indices identify the
    source stroke for every retained stroke so progress can keep referring to
    the user's original plan.
    """

    if not is_native(plan, plan.width, plan.height):
        raise ValueError("Only a native one-texel plan can omit unreachable texels")
    groups: list[ColorGroup] = []
    retained: list[int] = []
    source_index = 0
    for group in plan.color_groups:
        strokes: list[Stroke] = []
        covered = 0
        for stroke in group.strokes:
            if stroke.start_y in rows:
                source_index += 1
                continue
            low, high = sorted((stroke.start_x, stroke.end_x))
            segments: list[tuple[int, int]] = []
            start: int | None = None
            for column in range(low, high + 1):
                if column not in columns:
                    start = column if start is None else start
                elif start is not None:
                    segments.append((start, column - 1))
                    start = None
            if start is not None:
                segments.append((start, high))
            if stroke.end_x < stroke.start_x:
                segments.reverse()
            for first, last in segments:
                if stroke.end_x < stroke.start_x:
                    first, last = last, first
                strokes.append(Stroke(first, stroke.start_y, last, stroke.end_y))
                covered += abs(last - first) + 1
                retained.append(source_index)
            source_index += 1
        groups.append(ColorGroup(group.color, tuple(strokes), covered, 1))
    result = PaintPlan(
        width=plan.width,
        height=plan.height,
        color_groups=tuple(groups),
        unpainted_pixels=plan.width * plan.height - _painted_texels(groups, plan.width, plan.height),
    )
    return result, tuple(retained)


def _painted_texels(groups: list[ColorGroup], columns: int, rows: int) -> int:
    covered = np.zeros((rows, columns), dtype=np.bool_)
    for group in groups:
        for stroke in group.strokes:
            x0, x1 = sorted((stroke.start_x, stroke.end_x))
            covered[stroke.start_y, x0 : x1 + 1] = True
    return int(covered.sum())


__all__ = [
    "band_rows",
    "cell_span",
    "is_native",
    "nativize_plan",
    "nativize_with_origins",
    "omit_unreachable_texels",
    "stroke_index_map",
]
