"""Check dashboard lineage/event columns and plot rendering on a tiny hand-made cell table."""

from pathlib import Path

import param
import polars as pl
import pytest
from bokeh.plotting import figure as BokehFigure
from matplotlib.figure import Figure

from napari_mm3 import dashboard

# A divides into B and C; B divides into D and E. Lengths grow 2 -> 4 within each cell.
CELLS = {
    # id: (parent, daughters, birth time s, lengths)
    "A": (None, ["B", "C"], 0, [2.0, 3.0, 4.0]),
    "B": ("A", ["D", "E"], 3600, [2.0, 3.0, 4.0]),
    "C": ("A", None, 3600, [2.1, 3.1]),
    "D": ("B", None, 7200, [2.2, 3.2, 4.2]),
    "E": ("B", None, 7200, [2.3, 3.3]),
}


@pytest.fixture
def cells(tmp_path: Path) -> pl.DataFrame:
    return write_and_load(CELLS, tmp_path)


def write_and_load(cell_specs: dict, tmp_path: Path) -> pl.DataFrame:
    """Write `cell_specs` (as in CELLS) as a parquet table and load it."""
    rows = []
    for cell_id, (parent, daughters, t0_s, lengths) in cell_specs.items():
        n = len(lengths)
        rows.append(
            dict(
                id=cell_id,
                fov=1,
                peak=2,
                pxl2um=0.1,
                parent_id=parent,
                daughter_ids=daughters,
                time_idxs=[t0_s // 600 + 1 + i for i in range(n)],
                labels=[1] * n,
                abs_times_s=[t0_s + 600.0 * i for i in range(n)],
                abs_division_time_s=t0_s + 600.0 * n if daughters else None,
                elong_rate_per_hr=1.0,
                delta_um=1.0,
                septum_position_fraction=0.5,
                complete=bool(daughters),
                strain="ctrl" if cell_id in "ABD" else "mut",
                lengths_um=lengths,
                widths_um=[1.0] * n,
                areas_um2=[3.0] * n,
                volumes_um3=[2.0] * n,
                tot_fls=dict(sub_c2=[10.0 * i for i in range(n)]),
                area_avg_fl_px2=dict(sub_c2=[1.0] * n),
                vol_avg_fl_px3=dict(sub_c2=[0.5] * n),
            )
        )
    folder = tmp_path / "exp1"
    folder.mkdir()
    pl.DataFrame(rows).write_parquet(folder / "celldf.parquet")
    return dashboard.load_cells(folder / "celldf.parquet")


def test_lineage_and_events(cells: pl.DataFrame) -> None:
    by_id = {r["id"]: r for r in cells.iter_rows(named=True)}
    assert [by_id[i]["lineage_id"] for i in "ABCDE"] == ["A", "A", None, "A", None]
    assert [by_id[i]["generation"] for i in "ABCDE"] == [0, 1, None, 2, None]
    assert by_id["A"]["length_um_birth"] is None
    assert by_id["B"]["length_um_birth"] == 2.0
    assert by_id["A"]["length_um_division"] == 4.0
    assert by_id["B"]["length_um_division"] == 4.0
    assert by_id["D"]["length_um_division"] is None
    assert by_id["B"]["generation_time_min"] == 30.0
    assert by_id["A"]["generation_time_min"] is None  # birth not observed
    assert by_id["B"]["tot_fls_sub_c2_division"] == 20.0


def test_frame_table_has_one_row_per_cell_frame(cells: pl.DataFrame) -> None:
    frames = dashboard.frame_table(cells)
    assert len(frames) == 3 + 3 + 2 + 3 + 2
    assert frames["time_h"].max() == pytest.approx(8400 / 3600)
    # time_idxs start at 1 in the fixture; frames count from the first acquisition.
    assert frames["frame"].min() == 0
    assert frames.filter(id="D")["frame"].to_list() == [12, 13, 14]
    # B is born at 3600 s, divides at 5400 s, and is imaged every 600 s.
    assert frames.filter(id="B")["cycle_fraction"].to_list() == pytest.approx(
        [0, 1 / 3, 2 / 3]
    )
    # A's birth was not observed, so it has no cycle fraction.
    assert frames.filter(id="A")["cycle_fraction"].null_count() == 3


def test_axis_label() -> None:
    assert dashboard.axis_label("length_um_birth") == "length at birth (µm)"
    assert dashboard.axis_label("vol_avg_fl_px3_sub_c2") == (
        "fluorescence / volume sub_c2 (AU/px³)"
    )
    with pytest.raises(KeyError):
        dashboard.axis_label("nonsense")


def test_every_plot_type_returns_a_figure(cells: pl.DataFrame) -> None:
    frames = dashboard.frame_table(cells)
    for plot_type in dashboard.PLOT_TYPES.values():
        plot = plot_type(cells, color_by="none")
        if plot_type is dashboard.Lineage:
            plot.min_generations = 3  # the fixture's lineage A -> B -> D
        assert isinstance(plot.plot(cells, frames), (Figure, BokehFigure))


def test_subtract_strain_requires_color_by_strain(cells: pl.DataFrame) -> None:
    frames = dashboard.frame_table(cells)
    plot = dashboard.TimeCourseAlive(cells, color_by="none", subtract_strain="ctrl")
    with pytest.raises(ValueError):
        plot.plot(cells, frames)


def test_lineage_window_keeps_only_lineages_inside_it(cells: pl.DataFrame) -> None:
    # Lineage A -> B -> D runs from 0 h to 8400 s = 2.33 h.
    frames = dashboard.frame_table(cells)
    plot = dashboard.Lineage(cells, color_by="none", min_generations=3)
    assert plot.lineage_window_h == pytest.approx((0.0, 8400 / 3600))
    plot.plot(cells, frames)
    plot.lineage_window_h = (0.0, 2.0)
    with pytest.raises(ValueError, match="no lineages"):
        plot.plot(cells, frames)


def test_adding_a_table_updates_plot_colors_before_rerender(
    cells: pl.DataFrame, tmp_path: Path
) -> None:
    """Watchers fire only once every plot knows the new strains and experiments."""
    filters = dashboard.Filters(cells, {"exp1": tmp_path / "exp1"})
    plot = dashboard.Histogram(cells)
    new_cells = cells.with_columns(
        experiment=pl.lit("exp2"), strain=pl.lit("new_strain")
    )
    rendered = []

    def rerender(event: param.parameterized.Event) -> None:
        rendered.append(plot.plot(*filters.filtered()))

    filters.param.watch(rerender, "experiments")
    with param.parameterized.batch_call_watchers(filters):
        filters.add_cells(new_cells, tmp_path / "exp2")
        plot.set_data(filters.cells)
    assert len(rendered) == 1


def test_division_with_a_one_frame_daughter_is_not_counted(tmp_path: Path) -> None:
    # E is seen only at frame 12, before the last frame (D's 14): B's division
    # into D and E is segmentation flicker.
    flicker = CELLS | {"E": ("B", None, 7200, [2.3])}
    by_id = {
        r["id"]: r for r in write_and_load(flicker, tmp_path).iter_rows(named=True)
    }
    assert by_id["B"]["daughter_ids"] is None
    assert by_id["B"]["length_um_division"] is None
    assert by_id["B"]["generation_time_min"] is None
    assert by_id["D"]["parent_id"] is None
    assert by_id["D"]["length_um_birth"] is None
    # The lineage stops at B; D starts its own.
    assert [by_id[i]["lineage_id"] for i in "ABD"] == ["A", "A", "D"]
    # A's division is unaffected.
    assert by_id["A"]["length_um_division"] == 4.0
