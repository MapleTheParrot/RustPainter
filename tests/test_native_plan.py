"""Any plan becomes one Size-1 stroke per texel row, covering the same texels."""

from __future__ import annotations

import numpy as np

from app.models import ColorGroup, PaintPlan, Stroke
from app.native_plan import (
    cell_span,
    is_native,
    nativize_plan,
    nativize_with_origins,
    omit_unreachable_texels,
    stroke_index_map,
)
from app.verification import plan_layers


def _coverage(plan: PaintPlan) -> np.ndarray:
    indices, _under, _palette = plan_layers(plan)
    return indices


def _cell_of(texel: int, cells: int, texels: int) -> int:
    return ((2 * texel + 1) * cells) // (2 * texels)


def test_cells_tile_the_texels_exactly() -> None:
    spans = [cell_span(i, 257, 512) for i in range(257)]
    assert spans[0][0] == 0 and spans[-1][1] == 511
    assert all(b[0] == a[1] + 1 for a, b in zip(spans, spans[1:]))
    assert cell_span(3, 512, 1024) == (6, 7)
    # Every texel belongs to the cell its centre falls in, both ways round.
    for cells, texels in ((257, 512), (6, 13), (1024, 1000), (512, 489), (3, 1)):
        for i in range(cells):
            start, end = cell_span(i, cells, texels)
            owned = [t for t in range(texels) if _cell_of(t, cells, texels) == i]
            if owned:
                assert (start, end) == (owned[0], owned[-1])
            else:
                assert start > end  # more cells than texels: this one owns none


def test_a_native_single_brush_plan_is_left_alone() -> None:
    plan = PaintPlan(4, 2, (ColorGroup((1, 2, 3), (Stroke(0, 0, 3, 0),), 4),))
    assert is_native(plan, 4, 2)
    assert nativize_plan(plan, 4, 2) is plan
    assert stroke_index_map(plan, plan) == [0]


def test_unreachable_frame_edges_are_removed_without_painting_their_neighbours() -> None:
    plan = PaintPlan(
        8,
        3,
        (ColorGroup((1, 2, 3), (Stroke(0, 0, 7, 0), Stroke(7, 1, 0, 1), Stroke(0, 2, 7, 2)), 24),),
    )
    clipped, sources = omit_unreachable_texels(plan, {0, 7}, {2})
    assert clipped.color_groups[0].strokes == (Stroke(1, 0, 6, 0), Stroke(6, 1, 1, 1))
    assert clipped.color_groups[0].pixel_count == 12
    assert clipped.unpainted_pixels == 12
    assert sources == (0, 1)


def test_a_coarse_plan_paints_every_texel_once_in_its_cells_final_colour() -> None:
    red, blue = (200, 0, 0), (0, 0, 200)
    plan = PaintPlan(
        4,
        2,
        (
            ColorGroup(red, (Stroke(0, 0, 3, 0), Stroke(3, 1, 1, 1)), 7),
            ColorGroup(blue, (Stroke(2, 1, 2, 1),), 1),
        ),
    )
    native, origins = nativize_with_origins(plan, 8, 4)
    assert (native.width, native.height) == (8, 4)
    assert [g.color for g in native.color_groups] == [red, blue]
    assert all(g.brush_diameter == 1 for g in native.color_groups)
    # The final colour of every texel is the final colour of its cell.
    coarse = _coverage(plan)
    fine = _coverage(native)
    for v in range(4):
        for u in range(8):
            assert fine[v, u] == coarse[v // 2, u // 2]
    # The blue cell was painted red first in the plan; on the sign its
    # texels are painted blue once, so red's runs go round them.
    assert native.color_groups[1].strokes == (Stroke(4, 2, 5, 2), Stroke(5, 3, 4, 3))
    red_rows = sorted((min(s.start_x, s.end_x), s.start_y, max(s.start_x, s.end_x)) for s in native.color_groups[0].strokes)
    assert red_rows == [(0, 0, 7), (0, 1, 7), (2, 2, 3), (2, 3, 3), (6, 2, 7), (6, 3, 7)]
    # Cell (0, 1) is under no stroke, so its two-by-two texels stay bare.
    assert sum(g.pixel_count for g in native.color_groups) == 28
    assert native.unpainted_pixels == 4
    # Every stroke names the plan stroke that gave its texels their colour,
    # in plan order, so progress and a resumed job's place still refer to
    # the plan the user saw.
    assert list(origins) == sorted(origins)
    assert set(origins) == {0, 1, 2}
    assert stroke_index_map(plan, native) == list(origins)


def test_fill_bands_cover_their_texel_rows_and_non_integer_ratios_still_tile() -> None:
    plan = PaintPlan(
        6,
        5,
        (ColorGroup((9, 9, 9), (Stroke(1, 2, 4, 2),), 12, brush_diameter=3),),
    )
    native = nativize_plan(plan, 13, 11)  # 13/6 and 11/5 texels per cell
    coarse = _coverage(plan)
    fine = _coverage(native)
    for v in range(11):
        for u in range(13):
            assert fine[v, u] == coarse[_cell_of(v, 5, 11), _cell_of(u, 6, 13)]
    assert native.unpainted_pixels == int((fine < 0).sum())


def test_a_plan_finer_than_the_sign_is_resampled_without_painting_a_texel_twice() -> None:
    """A plan made for the whole texture when the frame hides a band of it
    (1024 cells for 1000 visible texels, live) has cells that share a texel;
    the texel takes the cell its centre falls in, once."""

    red, blue = (200, 0, 0), (0, 0, 200)
    strokes = tuple(Stroke(0, y, 15, y) for y in range(4))
    plan = PaintPlan(
        16,
        4,
        (ColorGroup(red, strokes, 64), ColorGroup(blue, (Stroke(5, 1, 5, 1),), 1)),
    )
    native, origins = nativize_with_origins(plan, 13, 3)
    fine = _coverage(native)
    assert fine.shape == (3, 13)
    assert (fine >= 0).all()
    covered = np.zeros((3, 13), dtype=int)
    for group in native.color_groups:
        for stroke in group.strokes:
            x0, x1 = sorted((stroke.start_x, stroke.end_x))
            covered[stroke.start_y, x0 : x1 + 1] += 1
    assert (covered == 1).all()
    assert len(origins) == native.stroke_count
    assert list(origins) == sorted(origins)
