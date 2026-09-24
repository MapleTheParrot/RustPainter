from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from app.input_controller import MockInputController
from app.brush_calibration import format_brush_size
from app.models import ColorGroup, PaintPlan, ScreenRect, Stroke
from app.native_plan import nativize_with_origins
from app.painter import Painter, PainterSettings
from app.profiles import CalibrationProfile
from app.resume_record import plan_fingerprint, record_for_job
from app.sign_export import ExportWatcher, SignExport, load_export
from app.verification import plan_expectations, stroke_coverage


class RealishInput(MockInputController):
    emits_real_input = True


def plan():
    # Last texel deliberately left unpainted.
    return PaintPlan(4, 2, (ColorGroup((200, 30, 30), (Stroke(0, 0, 3, 0), Stroke(0, 1, 2, 1)), 7),))


def painter_job(opacity=0.4):
    profile = CalibrationProfile.new(
        "Opacity", canvas=ScreenRect(100, 100, 400, 200),
        hex_color_box=ScreenRect(600, 100, 60, 20),
        opacity_box=ScreenRect(600, 150, 60, 20),
        download_button=ScreenRect(700, 100, 20, 20),
        clear_button=ScreenRect(750, 100, 20, 20),
    )
    painter = Painter(RealishInput())
    painter.configure(plan(), profile, PainterSettings(brush_opacity=opacity, verify_passes=1))
    return painter, painter._job


def exported(alpha):
    alpha = np.asarray(alpha, dtype=np.uint8)
    # Different RGB is intentional: it must not cause translucent recoloring.
    return SignExport(np.zeros((*alpha.shape, 3), dtype=np.float32), alpha >= 250, "test", alpha)


def test_alpha_survives_loading_cropping_and_moving(tmp_path):
    watcher = ExportWatcher(tmp_path)
    watcher.snapshot()
    rgba = np.zeros((2, 4, 4), dtype=np.uint8)
    rgba[:, :, 3] = [[0, 1, 100, 255], [128, 249, 250, 0]]
    path = tmp_path / "texture.png"
    Image.fromarray(rgba).save(path)
    export = load_export(path)
    assert export.coverage(0.4).sum() == 6
    assert export.coverage(1).sum() == 2
    kept = watcher.collect(sleep=lambda _: None, keep_copy_in=tmp_path / "run")
    np.testing.assert_array_equal(kept.alpha_values, rgba[:, :, 3])
    np.testing.assert_array_equal(kept.window(1, 0, 2, 2).alpha_values, rgba[:, 1:3, 3])


def test_exact_size_raw_export_survives_anchor_failure(monkeypatch):
    painter, job = painter_job(0.9)
    raw = exported(np.zeros((2, 4)))
    job.export_usable = False
    job.raw_full_texture_export = True
    seen = []
    monkeypatch.setattr(
        painter,
        "_export_texture",
        lambda *a, **kw: seen.append(kw) or raw,
    )

    assert painter._export_sign(job, 0, why="opacity baseline") is raw
    assert seen == [{"why": "opacity baseline", "raw": True}]


def test_final_repair_fills_only_untouched_required_texels(monkeypatch):
    painter, job = painter_job()
    exports = iter((exported([[100, 0, 1, 200], [80, 90, 100, 0]]),
                    exported([[100, 100, 1, 200], [80, 90, 100, 0]])))
    monkeypatch.setattr(painter, "_export_sign", lambda *a, **kw: next(exports))
    repairs = []
    monkeypatch.setattr(painter, "_execute_plan", lambda *a, **kw: repairs.append(kw["plan"]))
    for name in ("_learn_cell_nudges", "_touch_up_probe_batches", "_escalate_touch_up_brush"):
        monkeypatch.setattr(painter, name, lambda *a, **kw: pytest.fail("No RGB guesses or wider repair brushes"))
    painter._verify_and_touch_up(job)
    assert len(repairs) == 1
    indices, _ = plan_expectations(repairs[0])
    assert np.argwhere(indices >= 0).tolist() == [[0, 1]]


def test_interim_audit_preserves_partial_alpha(monkeypatch):
    painter, job = painter_job()
    export = exported([[100, 0, 1, 200], [80, 90, 100, 0]])
    monkeypatch.setattr(painter, "_export_sign", lambda *a, **kw: export)
    indices, palette = plan_expectations(job.plan)
    layers = (indices, palette, painter._final_group_map(job.plan), painter._final_run_length_map(job.plan))
    repairs = []
    monkeypatch.setattr(painter, "_execute_plan", lambda *a, **kw: repairs.append(kw["plan"]))
    assert painter._interim_audit(job, 1, layers)
    indices, _ = plan_expectations(repairs[0])
    assert np.argwhere(indices >= 0).tolist() == [[0, 1]]


def test_no_screenshot_repainting_when_translucent_export_is_missing(monkeypatch):
    painter, job = painter_job()
    monkeypatch.setattr(painter, "_export_sign", lambda *a, **kw: None)
    monkeypatch.setattr(painter, "_execute_plan", lambda *a, **kw: pytest.fail("Must not repaint from RGB"))
    with pytest.raises(RuntimeError, match="translucent paint cannot be checked safely"):
        painter._verify_and_touch_up(job)


def test_screenshot_confirmation_is_skipped_for_translucent_paint():
    painter, job = painter_job()
    job.settings = replace(job.settings, confirm_strokes=True)
    assert painter._confirmation_for(job, job.plan) is None
    assert "texture alpha" in painter.confirmation_summary.skipped_reason


def test_unfilled_holes_still_fail_after_repair_budget(monkeypatch):
    painter, job = painter_job()
    monkeypatch.setattr(painter, "_export_sign", lambda *a, **kw: exported([[100, 0, 100, 100], [100, 100, 100, 0]]))
    repairs = []
    monkeypatch.setattr(painter, "_execute_plan", lambda *a, **kw: repairs.append(kw["plan"]))
    with pytest.raises(RuntimeError, match="1 required texel still untouched"):
        painter._verify_and_touch_up(job)
    assert len(repairs) == 1


def test_single_coat_removes_underpainting_and_keeps_resume_origins():
    original = PaintPlan(4, 1, (
        ColorGroup((200, 0, 0), (Stroke(0, 0, 3, 0),), 4),
        ColorGroup((0, 0, 200), (Stroke(1, 0, 2, 0),), 2),
    ))
    single, origins = nativize_with_origins(original, 4, 1, single_coat=True)
    visits = np.zeros((1, 4), dtype=int)
    for group in single.color_groups:
        for stroke in group.strokes:
            visits[stroke_coverage(stroke, 0, visits.shape)] += 1
    assert visits.tolist() == [[1, 1, 1, 1]]
    assert origins == (0, 0, 1)
    np.testing.assert_array_equal(plan_expectations(single)[0], plan_expectations(original)[0])


def test_opacity_is_part_of_session_identity_and_not_retunable():
    solid = plan_fingerprint(plan())
    translucent = plan_fingerprint(plan(), brush_opacity=0.4)
    assert solid != translucent != plan_fingerprint(plan(), brush_opacity=0.6)
    record = record_for_job(plan(), settings={"painting": {"brush_opacity": 0.4}})
    assert record.fingerprint == translucent
    assert PainterSettings(brush_opacity=0.4).retuned(PainterSettings()).brush_opacity == 0.4


@pytest.mark.parametrize("value", [1.01, -0.01, True, float("nan"), float("inf"), "0.5"])
def test_invalid_opacity_is_rejected(value):
    with pytest.raises(ValueError, match="brush_opacity"):
        PainterSettings(brush_opacity=value)


@pytest.mark.parametrize("value", [0, 0.4, 1])
def test_opacity_accepts_rust_fraction_range(value):
    assert PainterSettings(brush_opacity=value).brush_opacity == value


def test_zero_opacity_is_formatted_as_zero_for_rust_input():
    assert format_brush_size(0) == "0"


def test_opacity_probe_is_cleared_and_applies_requested_value(monkeypatch):
    painter, job = painter_job()
    values = []
    monkeypatch.setattr(painter, "_write_brush_size", lambda box, value, *a: values.append((box, value)))
    for name in ("_clear_canvas", "_select_color", "_screen_stroke"):
        monkeypatch.setattr(painter, name, lambda *a, **kw: None)
    exports = iter((exported(np.zeros((2, 4))), exported([[0, 0, 0, 0], [0, 100, 0, 0]]), exported(np.zeros((2, 4)))))
    monkeypatch.setattr(painter, "_export_sign", lambda *a, **kw: next(exports))
    painter._probe_opacity(job)
    assert values == [(job.target.opacity_box, 0.4)]


def test_opacity_probe_retries_a_stale_nonclear_baseline(monkeypatch):
    painter, job = painter_job(0.9)
    values = []
    clears = []
    monkeypatch.setattr(
        painter, "_write_brush_size", lambda box, value, *a: values.append(value)
    )
    monkeypatch.setattr(painter, "_clear_canvas", lambda *a, **kw: clears.append(1))
    for name in ("_select_color", "_screen_stroke"):
        monkeypatch.setattr(painter, name, lambda *a, **kw: None)
    exports = iter(
        (
            exported([[0, 0, 0, 0], [0, 10, 0, 0]]),  # stale first baseline
            exported(np.zeros((2, 4))),
            exported([[0, 0, 0, 0], [0, 100, 0, 0]]),
            exported(np.zeros((2, 4))),
        )
    )
    monkeypatch.setattr(painter, "_export_sign", lambda *a, **kw: next(exports))

    painter._probe_opacity(job)

    assert values == [0.9]
    assert len(clears) == 3


def test_opacity_field_types_fraction_and_commits_like_size(monkeypatch):
    painter, job = painter_job(0.9)
    keys = []
    monkeypatch.setattr(painter, "_safe_click", lambda *a, **kw: None)
    monkeypatch.setattr(painter, "_interruptible_sleep", lambda *a, **kw: None)
    monkeypatch.setattr(painter, "_press_field_key", lambda key, epoch: keys.append(key))

    painter._apply_opacity(job, 0)

    assert keys == (
        ["BACKSPACE"] * 6
        + ["DELETE"] * 6
        + ["0", painter._VK_PERIOD, "9", "ENTER"]
    )


def test_opacity_calibration_is_saved_with_profile():
    _, job = painter_job()
    profile = CalibrationProfile.new("Opacity", opacity_box=job.target.opacity_box)
    assert CalibrationProfile.from_dict(profile.to_dict()).opacity_box == job.target.opacity_box
    assert CalibrationProfile.from_dict({"name": "Legacy"}).opacity_box is None


def test_opacity_is_reapplied_after_pause_before_next_stroke(monkeypatch):
    painter, job = painter_job()
    values = []
    for name in ("_checkpoint", "_interruptible_sleep", "_anti_afk_break_if_due", "_select_color"):
        monkeypatch.setattr(painter, name, lambda *a, **kw: None)
    monkeypatch.setattr(painter, "_write_brush_size", lambda box, value, *a: values.append(value))
    def stroke(*args, **kwargs):
        assert values[-1] == 0.4
        painter._pause_generation += 1
    monkeypatch.setattr(painter, "_execute_stroke", stroke)
    painter._execute_plan(job)
    assert values == [0.4, 0.4]


def test_resumed_job_never_probes_or_clears_opacity(monkeypatch):
    painter, job = painter_job()
    job.start_stroke = 1
    monkeypatch.setattr(painter, "_clear_canvas", lambda *a, **kw: pytest.fail("Must preserve resumed artwork"))
    painter._probe_opacity(job)


def test_opacity_settings_persist_and_old_settings_default_to_solid(tmp_path):
    from app.settings import SettingsStore
    store = SettingsStore(tmp_path / "settings.json")
    settings = store.load()
    assert settings["painting"]["brush_opacity"] == 1
    settings["painting"]["brush_opacity"] = 0.375
    store.save(settings)
    assert PainterSettings.from_mapping(store.load()).brush_opacity == 0.375


def test_fully_resumed_job_keeps_opacity_without_startup_probe(monkeypatch):
    from app.painter import PainterState
    painter, job = painter_job()
    job.start_stroke = job.plan.stroke_count
    job.settings = replace(job.settings, countdown_seconds=0)
    values = []
    monkeypatch.setattr(painter, "_write_brush_size", lambda box, value, *a: values.append(value))
    for name in ("_checkpoint", "_confirm_painting_ui", "_select_brush", "_prepare_resumed_sign",
                 "_adopt_native_plan", "_execute_plan", "_verify_and_touch_up"):
        monkeypatch.setattr(painter, name, lambda *a, **kw: None)
    monkeypatch.setattr(painter, "_probe_opacity", lambda *a: pytest.fail("Never probe resumed artwork"))
    painter._run_job()
    assert painter.state is PainterState.COMPLETED
    assert values == [0.4]


def test_fresh_job_calibrates_solid_then_applies_selected_opacity(monkeypatch):
    painter, job = painter_job(0.9)
    job.settings = replace(job.settings, countdown_seconds=0)
    values = []
    monkeypatch.setattr(
        painter, "_write_brush_size", lambda box, value, *a: values.append(value)
    )
    for name in (
        "_checkpoint",
        "_confirm_painting_ui",
        "_select_brush",
        "_calibrate_brush_for_plan",
        "_adopt_native_plan",
        "_execute_plan",
        "_verify_and_touch_up",
    ):
        monkeypatch.setattr(painter, name, lambda *a, **kw: None)
    monkeypatch.setattr(painter, "_probe_opacity", lambda job: painter._apply_opacity(job, 0))

    painter._run_job()

    assert values == [1.0, 0.9]
