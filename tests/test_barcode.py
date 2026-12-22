"""Check barcode decoding and stage-based numbering with synthetic data."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from napari.components import ViewerModel
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

from napari_mm3 import _barcode
from napari_mm3._barcode import (
    AssignmentStatus,
    Band,
    LimiterSide,
    RunParams,
    TrenchEdge,
    find_barcode_row,
    make_barcode_layers,
    measure_frame_edge,
    orient_trench_band,
    read_row_barcodes,
)


@pytest.mark.parametrize("pixel_size_um", [0.065, 0.11])
@pytest.mark.parametrize(
    ("left_height", "right_height", "inferred_side"),
    [(100, 100, None), (15, 100, LimiterSide.LEFT), (100, 15, LimiterSide.RIGHT)],
)
def test_read_barcode_with_weak_bit(
    left_height: int,
    right_height: int,
    inferred_side: LimiterSide | None,
    pixel_size_um: float,
) -> None:
    columns_px = np.arange(round(39.0 / pixel_size_um))
    left_px = 9.75 / pixel_size_um
    spacing_px = 17.615 / pixel_size_um
    sigma_px = 0.39 / pixel_size_um
    rng = np.random.default_rng(1)
    profile = 1000 + rng.normal(0, 0.8, len(columns_px))
    # Slot 2 is weak and stays below the bright-run threshold even though
    # its fitted peak is above the bit threshold. Slot 8 is also on.
    for slot, height in [(0, left_height), (2, 12), (8, 50), (9, right_height)]:
        center_px = left_px + slot * spacing_px / 9
        profile += height * np.exp(-0.5 * ((columns_px - center_px) / sigma_px) ** 2)
    image = np.tile(profile, (64, 1))

    params = RunParams()
    (read,) = read_row_barcodes(
        image, barcode_row=20, pixel_size_um=pixel_size_um, params=params
    )

    assert read.value == (64 + 1) * 20
    assert read.inferred_limiter is inferred_side
    assert not read.horizontal_clipping_risk
    assert read.left_px == pytest.approx(left_px, abs=0.5)
    assert read.right_px == pytest.approx(left_px + spacing_px, abs=0.5)
    np.testing.assert_array_equal(
        read.bit_scores > params.min_dot_snr,
        [True, False, False, False, False, False, True],
    )
    if inferred_side:
        assert read.partner_score > params.min_dot_snr
        assert read.spacing_px == pytest.approx(spacing_px)
    else:
        assert np.isnan(read.partner_score)


@pytest.mark.parametrize(
    ("dot_height", "edge_height", "expected_ids"),
    [(4, 0, []), (50, 500, [0])],
    ids=["noise-at-end-dot-spacing", "real-zero-with-bright-edge"],
)
def test_barcode_zero_requires_two_distinct_end_dots(
    dot_height: int, edge_height: int, expected_ids: list[int]
) -> None:
    # Two dots 180 px apart and no bit dots encode trap zero.
    pixel_size_um = _barcode.LIMITER_SPACING_UM / 180
    columns_px = np.arange(400)
    profile = np.tile([-1.0, 1.0], 200)
    for center_px in (100, 280):
        profile += dot_height * np.exp(-0.5 * ((columns_px - center_px) / 4) ** 2)
    profile[-1] += edge_height

    reads = read_row_barcodes(
        profile[None, :], barcode_row=0, pixel_size_um=pixel_size_um, params=RunParams()
    )
    assert [read.value for read in reads] == expected_ids


def test_flat_strip_has_no_barcode_signal() -> None:
    image = np.full((32, 400), 1000.0)
    with np.errstate(invalid="raise", divide="raise"):
        profile = _barcode.barcode_profile(image, barcode_row=0, pixel_size_um=0.1)
    np.testing.assert_array_equal(profile, 0)


def test_frame_accepts_measured_spacing_inside_half_slot() -> None:
    # Use a 180 px nominal spacing so the half-slot cutoff is 10 px.
    pixel_size_um = _barcode.LIMITER_SPACING_UM / 180
    columns_px = np.arange(400)
    profile = np.random.default_rng(1).normal(0, 0.8, len(columns_px))
    # The measured spacing is 189 px. Slot 8 is at 268 px, 8 px from its
    # nominal center, and too faint to be considered an end dot.
    for center_px, height in [(100, 100), (268, 12), (289, 100)]:
        profile += height * np.exp(-0.5 * ((columns_px - center_px) / 4) ** 2)
    phase = np.full((400, len(columns_px)), 1000.0)
    edge_row_px = 360
    barcode_row_px = edge_row_px + round(-28.6 / pixel_size_um)
    phase[barcode_row_px] += profile
    edge = TrenchEdge(
        edge_row_px, 0.0, 0.0, False, np.empty(0), np.empty(0), np.empty(0, dtype=bool)
    )
    geometry = _barcode._BarcodeGeometry(0.0, barcode_row_px - edge_row_px)

    _, expected_row_px, row_px, (read,) = _barcode._read_frame_barcodes(
        phase, Band(0, 400, 0, 400), edge, geometry, pixel_size_um, RunParams()
    )

    assert expected_row_px == row_px == barcode_row_px
    assert read.clean
    assert read.value == 20
    assert read.x_px == pytest.approx(289, abs=0.5)


@pytest.mark.parametrize("right_px", [269, 270, 290, 291])
def test_reject_limiter_spacing_at_or_beyond_half_slot(right_px: int) -> None:
    pixel_size_um = _barcode.LIMITER_SPACING_UM / 180
    # Symmetric peaks place the centers on integer pixels after interpolation.
    profile = np.tile([-0.01, 0.01], 200)
    profile[[100, right_px]] = 1

    assert _barcode._limiter_pairs(profile, pixel_size_um, RunParams()) == []


@pytest.mark.parametrize("pixel_size_um", [0.065, 0.11])
@pytest.mark.parametrize("traps_below", [False, True])
def test_find_barcode_row_on_trap_side(pixel_size_um: float, traps_below: bool) -> None:
    edge_row_px = 500
    offset_px = -round(28.6 / pixel_size_um)
    barcode_row_px = edge_row_px + offset_px
    phase = np.ones((560, 32))
    phase[barcode_row_px, ::2] = 2
    edge = TrenchEdge(
        edge_row_px,
        0.0,
        0.0,
        traps_below,
        np.empty(0),
        np.empty(0),
        np.empty(0, dtype=bool),
    )
    if traps_below:
        phase = phase[::-1]
        edge.y_px = len(phase) - 1 - edge_row_px

    oriented, edge_row = orient_trench_band(
        phase, Band(0, len(phase), 0, 32), edge, 0.0
    )

    assert edge_row == edge_row_px
    radius_px = round(_barcode.BARCODE_DOT_WIDTH_UM / pixel_size_um)
    assert find_barcode_row(oriented, edge_row + offset_px, radius_px) == barcode_row_px


def test_row_search_clips_window_to_visible_rows() -> None:
    image = np.zeros((40, 32))
    image[3, ::2] = 1
    image[4, ::2] = 2

    assert find_barcode_row(image, -9, 12) == 3
    assert find_barcode_row(image, -8, 12) == 4
    assert find_barcode_row(image, -13, 12) is None
    assert find_barcode_row(image, 52, 12) is None


@pytest.mark.parametrize("traps_below", [False, True])
def test_barcode_row_variance_follows_sloped_edge(traps_below: bool) -> None:
    rows_px, columns_px = np.indices((24, 161))
    slope = 0.05
    edge = TrenchEdge(
        12,
        np.degrees(np.arctan(slope)),
        0.0,
        traps_below,
        np.empty(0),
        np.empty(0),
        np.empty(0, dtype=bool),
    )
    band = Band(4, 21, 20, 101)
    barcode_offset_px = -4
    raw_barcode_rows_px = (16 if traps_below else 8) + slope * (columns_px - 80)
    dots = ((columns_px // 10) % 2) * np.exp(
        -0.5 * (rows_px - raw_barcode_rows_px) ** 2
    )
    offsets_px = np.arange(-10, 0)

    profile = _barcode.barcode_row_variance(dots, band, edge, offsets_px)

    assert offsets_px[np.nanargmax(profile)] == barcode_offset_px
    assert np.isnan(profile[offsets_px == -8]).all()


def test_offset_estimate_uses_visible_rows_and_ignores_one_bright_outlier() -> None:
    variances = np.array([[np.nan, 1, 4], [np.nan, 1, 6], [np.nan, 100, np.nan]])

    assert _barcode.estimate_barcode_offset(variances, np.arange(-9, -6)) == -7


def test_offset_estimate_requires_a_visible_row() -> None:
    with pytest.raises(ValueError, match="outside every trench image"):
        _barcode.estimate_barcode_offset(np.full((2, 3), np.nan), np.arange(-9, -6))


def test_acquisition_recenters_narrow_barcode_search(tmp_path: Path) -> None:
    pixel_size_um = 0.1
    paths = _barcode.InPaths(tmp_path / "synthetic.nd2")
    params = _barcode.gen_default_run_params(paths, pxl2um=pixel_size_um)
    edge_row_px = 360
    # The local search alone cannot reach the barcode from the nominal offset.
    barcode_offset_px = -309
    nominal_offset_px = round(_barcode.BARCODE_ROW_OFFSET_UM / pixel_size_um)
    radius_px = round(_barcode.BARCODE_DOT_WIDTH_UM / pixel_size_um)
    assert abs(barcode_offset_px - nominal_offset_px) > radius_px

    barcode_row_px = edge_row_px + barcode_offset_px
    shape = (410, 400)
    rows_px, columns_px = np.indices(shape)
    spacing_px = 17.615 / pixel_size_um
    dots = sum(
        np.exp(-0.5 * ((columns_px - (100 + slot * spacing_px / 9)) / 3.9) ** 2)
        for slot in (0, 8, 9)
    )
    rng = np.random.default_rng(1)
    images = []
    for fov in range(4):
        phase = rng.normal(1000, 0.8, shape)
        phase[edge_row_px] += 200
        phase[edge_row_px + 1 :] += 400
        phase[150:335] += 8 * np.cos(columns_px[150:335] * 2 * np.pi / 49)
        phase += 100 * dots * np.exp(-0.5 * ((rows_px - barcode_row_px) / 3) ** 2)
        if fov == 3:
            outlier_row_px = edge_row_px + nominal_offset_px + 17
            phase += 300 * dots * np.exp(-0.5 * ((rows_px - outlier_row_px) / 3) ** 2)
        images.append(phase if fov % 2 == 0 else phase[::-1])

    stage = SimpleNamespace(x=0, y=0)
    position = SimpleNamespace(stagePositionUm=stage)
    channel = SimpleNamespace(
        channel=SimpleNamespace(name=params.phase_channel), position=position
    )
    with patch.object(_barcode.nd2, "ND2File") as nd2_file:
        movie = nd2_file.return_value.__enter__.return_value
        movie.metadata.channels = [channel]
        movie.loop_indices = [{_barcode.AXIS.POSITION: i} for i in range(len(images))]
        movie.sizes = {_barcode.AXIS.Y: shape[0], _barcode.AXIS.X: shape[1]}
        movie.read_frame.side_effect = images.__getitem__
        movie.frame_metadata.return_value = SimpleNamespace(channels=[channel])

        trenches, geometry, _, _ = _barcode._measure_trenches(paths.nd2_path, params)

    assert geometry is not None
    assert geometry.offset_px == barcode_offset_px
    assert list(trenches) == [1, 2, 3, 4]
    for trench in trenches.values():
        (read,) = trench.barcodes
        assert read.clean
        assert read.value == 20


def test_measure_blank_frame_has_no_edge() -> None:
    image = np.full((606, 2568), 1000.0)

    band, _, edge = measure_frame_edge(
        image,
        label="synthetic",
        pixel_size_um=0.065,
        params=RunParams(),
    )

    assert band is not None
    assert edge is None


def test_find_nd2_file_uses_export_history_or_a_unique_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    first = tmp_path / "first.nd2"
    second = tmp_path / "second.nd2"
    first.touch()
    assert _barcode._find_nd2_file().samefile(first)
    second.touch()
    assert not _barcode._find_nd2_file().is_file()

    history = [
        ["TIFFExport", "timestamp", {"nd2_file": "second.nd2"}, {}, {}],
        ["CropTraps", "later", {}, {}, {}],
    ]
    Path("history.json").write_text(json.dumps(history))
    assert _barcode._find_nd2_file().samefile(second)

    # A different acquisition cannot replace a missing export source.
    second.unlink()
    assert not _barcode._find_nd2_file().is_file()


def test_detection_defaults_use_nd2_pixel_size(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.nd2"
    path.touch()
    with patch.object(_barcode.nd2, "ND2File") as nd2_file:
        movie = nd2_file.return_value.__enter__.return_value
        movie.voxel_size.return_value = SimpleNamespace(x=0.1, y=0.1)
        params = _barcode.gen_default_run_params(_barcode.InPaths(path))

    assert params.pxl2um == 0.1
    assert (params.trap_sample_start_px, params.trap_height_px) == (13, 195)


def test_rapid_input_changes_keep_controls_in_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    reader = _barcode.BarcodeReader(ViewerModel())
    try:
        reader.native.setAttribute(Qt.WA_DontShowOnScreen, True)
        reader.show()
        app.processEvents()
        windows = {w for w in app.topLevelWidgets() if w.isVisible()}

        # Change both inputs before Qt processes pending show events.
        assert not reader.preview_widget.enabled
        assert not reader.run_button.enabled
        path = Path("synthetic.nd2")
        path.touch()
        with patch.object(_barcode.nd2, "ND2File") as nd2_file:
            movie = nd2_file.return_value.__enter__.return_value
            movie.voxel_size.return_value = SimpleNamespace(x=0.1, y=0.1)
            reader["nd2_path"].value = path
        assert reader["pxl2um"].value == 0.1
        reader["pxl2um"].value = 0.11
        Path("masks.yaml").touch()
        reader["channel_masks"].value = Path("masks.yaml")
        app.processEvents()

        assert {w for w in app.topLevelWidgets() if w.isVisible()} == windows
        assert reader.preview_widget.visible and reader.preview_widget.enabled
        assert reader["trap_height_px"].visible
        assert reader["trap_height_px"].label == "Trap height (px)"
        assert reader.run_params.pxl2um == 0.11
        assert reader.run_params.trap_height_px == 195
    finally:
        reader.close()


def test_diagnostic_search_band_aligns_with_phase_pixels() -> None:
    image = np.random.default_rng(1).normal(1000, 2, (606, 2568))
    phase, overlay = make_barcode_layers(
        theme="dark",
        fov=1,
        reason="No usable barcode",
        image=image,
        expected_row_px=80,
        search_radius_px=20,
        row_px=86,
        profile=_barcode.barcode_profile(image, 86, pixel_size_um=0.065),
        brightness_fraction=0.25,
        reads=[],
    )
    np.testing.assert_array_equal(phase.data, image)

    # Sample above, inside and below the search band, away from the selected row.
    for row, shaded in [(40, False), (70, True), (120, False)]:
        world = phase.data_to_world((row, 1284))
        y, x = map(round, overlay.world_to_data(world))
        assert (overlay.data[y, x, 3] > 0) == shaded


def test_cli_help_shows_trap_height_and_brightness_threshold(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        _barcode._parse_cli_args(["--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--trap-height-px" in help_text
    assert "25%" in help_text


def test_cli_keeps_mask_gaps_and_fills_missing_barcode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nd2_path = tmp_path / "synthetic.nd2"
    masks_path = tmp_path / "synthetic_masks.yaml"
    output = tmp_path / "traps.csv"
    masks = {fov: {100: [[40, 80], [95, 105]]} for fov in range(1, 5)}
    # The fourth field has a missing mask between two masks 40 pixels apart.
    masks[4][140] = [[40, 80], [135, 145]]
    masks_path.write_text(yaml.safe_dump(masks))

    def measure_trenches(
        path: Path,
        params: RunParams,
    ) -> tuple[
        dict[int, _barcode._Trench], _barcode._BarcodeGeometry, tuple[int, int], float
    ]:
        assert path == nd2_path
        assert params == RunParams(
            phase_channel="Phase",
            full_frame=True,
            left_crop_px=20,
            pxl2um=0.065,
            trap_sample_start_px=15,
            trap_height_px=277,
            min_dot_snr=6.5,
            limiter_brightness_fraction=0.3,
        )
        trenches = {
            fov: _barcode._Trench(
                26.0 * (fov - 1),
                0.0,
                35.0,
                [_barcode._Barcode(100 + 20 * (fov - 1), 120.0, True)],
            )
            for fov in range(1, 4)
        }
        trenches[4] = _barcode._Trench(78.0, 0.0, 35.0, [])
        return trenches, _barcode._BarcodeGeometry(0.0, -440), (128, 301), 0.065

    monkeypatch.setattr(_barcode, "_measure_trenches", measure_trenches)

    in_paths, run_params, out_paths = _barcode._parse_cli_args(
        [
            f"--nd2-path={nd2_path}",
            f"--channel-masks={masks_path}",
            f"--output={output}",
            "--phase-channel=Phase",
            "--full-frame",
            "--left-crop-px=20",
            "--pxl2um=0.065",
            "--trap-sample-start-px=15",
            "--trap-height-px=277",
            "--min-dot-snr=6.5",
            "--limiter-brightness-fraction=0.3",
        ]
    )
    with pytest.warns(UserWarning, match=r"\b4\b"):
        _barcode.write_trap_assignments(in_paths, run_params, out_paths)

    assert output.read_text().splitlines() == [
        "fov,peak_id,trap_id",
        "1,100,100",
        "2,100,120",
        "3,100,140",
        "4,100,160",
        "4,140,158",
    ]


def test_export_leaves_ids_blank_past_trap_zero(tmp_path: Path) -> None:
    paths = _barcode.InPaths(tmp_path / "synthetic.nd2", tmp_path / "masks.yaml")
    output = tmp_path / "traps.csv"
    # The first field has trap zero at column 100 and a second mask one pitch right.
    masks = {1: {100: [[10, 20], [99, 101]], 110: [[10, 20], [109, 111]]}}
    paths.channel_masks.write_text(yaml.safe_dump(masks))
    trenches = {
        fov: _barcode._Trench(x, 0, 30, [_barcode._Barcode(x, 100, True)])
        for fov, x in enumerate((0, 20, 40), start=1)
    }
    geometry = _barcode._BarcodeGeometry(0.0, -286)
    with patch.object(
        _barcode, "_measure_trenches", return_value=(trenches, geometry, (61, 201), 0.1)
    ), pytest.warns(UserWarning, match="past trap zero"):
        _barcode.write_trap_assignments(paths, RunParams(), _barcode.OutPaths(output))

    assert output.read_text().splitlines() == [
        "fov,peak_id,trap_id",
        "1,100,0",
        "1,110,",
    ]


@pytest.mark.parametrize(
    ("limiter_px", "prediction", "expected"),
    [
        (np.nextafter(105.0, 100.0), 140, AssignmentStatus.DISAGREEMENT),
        (100, np.nextafter(140.5, 140.0), AssignmentStatus.DISAGREEMENT),
        (104.99999, 140.499999, AssignmentStatus.CONFIRMED),
    ],
)
def test_half_pitch_ties_remain_ambiguous_after_roundoff(
    limiter_px: float, prediction: float, expected: AssignmentStatus
) -> None:
    barcode = _barcode._Barcode(140, limiter_px, False)
    status = _barcode._barcode_agreement(
        [barcode], central_x_px=100, pitch_px=10, prediction=prediction
    )
    assert status is expected


@pytest.mark.filterwarnings("error::UserWarning")
def test_preview_counts_each_masked_fov_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _barcode.InPaths(tmp_path / "synthetic.nd2", tmp_path / "masks.yaml")
    masks = {fov: {100: [[10, 20], [99, 101]]} for fov in range(1, 7)}
    masks[1][110] = [[10, 20], [109, 111]]
    masks[7] = {}
    paths.channel_masks.write_text(yaml.safe_dump(masks))

    # One trap per µm, with clear calibration reads even in unmasked fields.
    trenches = {
        fov: _barcode._Trench(20 * fov, 0, 30, [_barcode._Barcode(20 * fov, 100, True)])
        for fov in range(1, 9)
    }
    trenches[4].barcodes = []
    trenches[5].barcodes.append(_barcode._Barcode(60, 100, False))
    trenches[6].barcodes = [_barcode._Barcode(80, 100, False)]
    geometry = _barcode._BarcodeGeometry(0.0, -286)
    monkeypatch.setattr(
        _barcode, "_measure_trenches", lambda *_: (trenches, geometry, (61, 201), 0.1)
    )

    preview = _barcode.preview_barcodes(paths, RunParams())
    assert preview.n_barcodes == 6
    assert (preview.n_assigned, preview.n_confirmed, preview.n_total) == (6, 3, 6)
    assert list(preview.fov_labels) == [4, 5, 6, 1, 2, 3]
    assert preview.fov_labels[4] == "No usable barcode · Trap IDs from stage XY"
    assert preview.fov_labels[5] == "Only some barcodes match the stage estimate"
    assert preview.fov_labels[6] == "No barcode matches the stage estimate"
    assert preview.calibration_error is None

    confirmed = _barcode.preview_barcodes(paths, RunParams(fovs="3, 1"))
    assert confirmed.n_confirmed == confirmed.n_total == 2
    assert list(confirmed.fov_labels.items()) == [
        (3, "Confirmed by barcode"),
        (1, "Confirmed by barcode"),
    ]

    # Calibrate with all trenches, even when only two selected FOVs have reads.
    selected = RunParams(fovs="1-2, 4")
    preview = _barcode.preview_barcodes(paths, selected)
    assert preview.n_barcodes == 2
    assert (preview.n_assigned, preview.n_confirmed, preview.n_total) == (3, 2, 3)
    assert list(preview.fov_labels) == [4, 1, 2]
    with pytest.warns(UserWarning, match=r"\b4\b"):
        traps = _barcode.locate_traps(paths, selected)
    assert traps.columns.tolist() == ["fov", "peak_id", "trap_id"]
    assert traps.fov.tolist() == [1, 1, 2, 4]
    with pytest.raises(ValueError, match="7"):
        _barcode.preview_barcodes(paths, RunParams(fovs="7"))

    # The other fields still calibrate when one masked FOV has no trench.
    del trenches[1]
    preview = _barcode.preview_barcodes(paths, RunParams())
    assert preview.n_barcodes == 5
    assert (preview.n_assigned, preview.n_confirmed, preview.n_total) == (5, 2, 6)
    assert preview.fov_labels[1] == "No trench edge"
    assert preview.calibration_error is None
    assert list(tmp_path.iterdir()) == [paths.channel_masks]


def test_preview_reports_failed_calibration_and_missing_trenches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _barcode.InPaths(tmp_path / "synthetic.nd2", tmp_path / "masks.yaml")
    masks = {fov: {100: [[10, 20], [99, 101]]} for fov in (1, 2, 3)}
    paths.channel_masks.write_text(yaml.safe_dump(masks))
    trenches = {1: _barcode._Trench(20, 0, 30, []), 2: _barcode._Trench(40, 0, 30, [])}
    geometry = _barcode._BarcodeGeometry(0.0, -286)
    monkeypatch.setattr(
        _barcode, "_measure_trenches", lambda *_: (trenches, geometry, (61, 201), 0.1)
    )

    preview = _barcode.preview_barcodes(paths, RunParams())
    assert preview.n_barcodes == 0
    assert (preview.n_assigned, preview.n_confirmed, preview.n_total) == (0, 0, 3)
    assert preview.fov_labels[1] == "No usable barcode"
    assert preview.fov_labels[3] == "No trench edge"
    with pytest.raises(ValueError, match="No ND2 trench geometry"):
        _barcode.locate_traps(paths, RunParams())

    trenches[1].barcodes.append(_barcode._Barcode(20, 100, True))
    trenches[2].barcodes.append(_barcode._Barcode(40, 100, True))
    trenches[3] = _barcode._Trench(60, 0, 30, [])
    preview = _barcode.preview_barcodes(paths, RunParams())
    assert (preview.n_barcodes, preview.n_assigned, preview.n_confirmed) == (2, 0, 0)
    assert preview.calibration_error and "three" in preview.calibration_error
    assert preview.fov_labels == {
        1: "Stage calibration failed",
        2: "Stage calibration failed",
        3: "No usable barcode",
    }
    with pytest.raises(ValueError, match="three"):
        _barcode.locate_traps(paths, RunParams())


@pytest.mark.parametrize(
    ("peaks", "message"),
    [
        ({100: [[10, 20], [99, 202]]}, "falls outside the ND2 frame"),
        (
            {100: [[10, 20], [99, 101]], 104: [[10, 20], [103, 105]]},
            "Duplicate trap IDs",
        ),
    ],
)
def test_preview_raises_for_invalid_mask_assignments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    peaks: dict[int, list[list[int]]],
    message: str,
) -> None:
    paths = _barcode.InPaths(tmp_path / "synthetic.nd2", tmp_path / "masks.yaml")
    paths.channel_masks.write_text(yaml.safe_dump({1: peaks}))
    # Three anchors give one trap per µm, or a pitch of 10 pixels.
    trenches = {
        fov: _barcode._Trench(20 * fov, 0, 30, [_barcode._Barcode(20 * fov, 100, True)])
        for fov in (1, 2, 3)
    }
    geometry = _barcode._BarcodeGeometry(0.0, -286)
    monkeypatch.setattr(
        _barcode, "_measure_trenches", lambda *_: (trenches, geometry, (61, 201), 0.1)
    )

    with pytest.raises(ValueError, match=message):
        _barcode.preview_barcodes(paths, RunParams())


def test_stage_calibration_requires_three_anchors() -> None:
    with pytest.raises(ValueError):
        _barcode._fit_stage_map(np.array([0.0, 26.0]), np.array([100, 120]))


def test_row_angle_uses_within_row_changes() -> None:
    stage_x_um = np.array([10.0, 30.0, 50.0, 60.0, 90.0])
    edge_y_um = np.array([1.0, 0.0, 119.0, 118.5, 117.0])
    rows = np.array([0, 0, 1, 1, 1])

    assert _barcode._row_angle_rad(stage_x_um, edge_y_um, rows) == pytest.approx(
        np.arctan(-0.05)
    )
