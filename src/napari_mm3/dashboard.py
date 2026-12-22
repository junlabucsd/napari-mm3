"""Browser dashboard for mother-machine cell tables: filter, then add live plots.

Install with `pip install napari-mm3[dashboard]`.

Run with `python -m napari_mm3.dashboard PATH [PATH ...] [--port 5006]`, where each
PATH is a cell table (`celldf.json` or `.parquet`, one row per cell). The server
listens on localhost only; from a remote machine use `ssh -L 5006:localhost:5006 host`
and open http://localhost:5006 locally. To serve other machines directly, pass
`--allow-origin HOST:PORT` for the address they will open; there is no login.

The lineage viewer reads trap images from `analysis/channels`, `analysis/segmented`
and `analysis/subtracted` next to each cell table.

Definitions:
- `{q}_birth` is quantity q in the cell's first frame, only for cells whose birth
  was observed (parent known); `{q}_division` is its value in the last frame, only
  for cells that divided.
- Lineages follow `daughter_ids[0]` from every root cell, as in
  `lineage_id` is the root's id, unique only within an experiment.
"""

import argparse
import functools
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import panel as pn
import param
import polars as pl
import tifffile
from bokeh.models import ColumnDataSource, HoverTool, Range1d
from bokeh.plotting import figure as BokehFigure
from bokeh.themes import Theme
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, LogFormatter, MultipleLocator
from numpy.typing import NDArray
from PIL import Image
from skimage.segmentation import find_boundaries

# Per-frame fluorescence structs in the raw table: one field per channel.
FL_STRUCTS = ["tot_fls", "area_avg_fl_px2", "vol_avg_fl_px3"]
# Raw per-frame list column -> per-frame quantity name.
FRAME_LISTS = {
    "lengths_um": "length_um",
    "widths_um": "width_um",
    "areas_um2": "area_um2",
    "volumes_um3": "volume_um3",
}
# Per-cell scalars read from the raw table.
RAW_CELL_QUANTITIES = ["elong_rate_per_hr", "delta_um", "septum_position_fraction"]
# Per-cell values that also make sense attached to each of the cell's frames.
PER_CELL_QUANTITIES = [*RAW_CELL_QUANTITIES, "generation_time_min"]
# Per-cell values with no birth/division variant.
CELL_SCALARS = [*PER_CELL_QUANTITIES, "birth_time_h"]
# Raw columns that load_cells keeps.
KEPT_COLUMNS = [
    "id",
    "fov",
    "peak",
    "pxl2um",
    "parent_id",
    "time_idxs",
    "labels",
    "daughter_ids",
    "abs_times_s",
    "abs_division_time_s",
    *RAW_CELL_QUANTITIES,
    "complete",
    "strain",
    *FRAME_LISTS,
]
MIN_PER_BIN = 5  # bins with fewer observations are left blank

# --------------------------------------------------------------------------
# Data layer
# --------------------------------------------------------------------------


def read_table(path: Path) -> pl.DataFrame:
    if path.suffix == ".parquet":
        return pl.read_parquet(path)
    return pl.read_json(path)


def assign_lineages(
    ids: list[str], parent_ids: list[str | None], daughter_ids: list[list[str] | None]
) -> tuple[list[str | None], list[int | None]]:
    """Return per-cell (lineage_id, generation) for cells on a root -> daughter_ids[0] chain."""
    first_daughter = {
        cell_id: daughters[0]
        for cell_id, daughters in zip(ids, daughter_ids)
        if daughters
    }
    lineage_of: dict[str, str] = {}
    generation_of: dict[str, int] = {}
    for root_id, parent_id in zip(ids, parent_ids):
        if parent_id is not None:
            continue
        cell_id: str | None = root_id
        generation = 0
        while cell_id is not None:
            lineage_of[cell_id] = root_id
            generation_of[cell_id] = generation
            cell_id = first_daughter.get(cell_id)
            generation += 1
    return (
        [lineage_of.get(i) for i in ids],
        [generation_of.get(i) for i in ids],
    )


def load_cells(path: Path) -> pl.DataFrame:
    """Load a cell table and add experiment, event, timing and lineage columns."""
    path = Path(path)
    raw = read_table(path)
    assert "strain" in raw.columns, f"{path}: no 'strain' column"
    assert raw["strain"].null_count() == 0, f"{path}: strain has null entries"

    fl_exprs = []
    for struct in FL_STRUCTS:
        for channel in raw.schema[struct].to_schema():  # type: ignore[union-attr]
            fl_exprs.append(
                pl.col(struct).struct.field(channel).alias(f"{struct}_{channel}")
            )
    cells = raw.select(*KEPT_COLUMNS, *fl_exprs).rename(FRAME_LISTS)

    frame_cols = list(FRAME_LISTS.values()) + [e.meta.output_name() for e in fl_exprs]
    # Count frames from the experiment's first acquisition: some tables number
    # time_idxs from 0, others from 1.
    first_idx = cells["time_idxs"].list.min().min()
    cells = cells.with_columns(
        pl.col("time_idxs").list.eval(pl.element() - first_idx).alias("frame")
    ).drop("time_idxs")

    # Workaround for segmentation flicker: a division whose daughter appears in
    # only one frame (other than the experiment's last) is not counted. The
    # mother is treated as not having divided, its daughters as having no
    # observed birth, and values that depend on that division are dropped.
    last_frame = cells["frame"].list.max().max()
    flicker_parents = (
        cells.filter(
            (pl.col("frame").list.len() == 1)
            & (pl.col("frame").list.first() < last_frame)
        )["parent_id"]
        .drop_nulls()
        .unique()
        .to_list()
    )
    flickered = pl.col("id").is_in(flicker_parents)
    born_of_flicker = pl.col("parent_id").is_in(flicker_parents).fill_null(False)
    cells = cells.with_columns(
        daughter_ids=pl.when(~flickered).then("daughter_ids"),
        abs_division_time_s=pl.when(~flickered).then("abs_division_time_s"),
        septum_position_fraction=pl.when(~flickered).then("septum_position_fraction"),
        delta_um=pl.when(~flickered & ~born_of_flicker).then("delta_um"),
        parent_id=pl.when(~born_of_flicker).then("parent_id"),
    )

    cells = cells.with_columns(
        experiment=pl.lit(path.parent.name),
        birth_frame=pl.col("frame").list.first(),
        birth_time_h=pl.col("abs_times_s").list.first() / 3600,
        # Only when birth was observed: otherwise the first frame isn't birth.
        generation_time_min=pl.when(pl.col("parent_id").is_not_null()).then(
            (pl.col("abs_division_time_s") - pl.col("abs_times_s").list.first()) / 60
        ),
    )
    cells = cells.with_columns(
        *[
            pl.when(pl.col("parent_id").is_not_null())
            .then(pl.col(q).list.first())
            .alias(f"{q}_birth")
            for q in frame_cols
        ],
        *[
            pl.when(pl.col("daughter_ids").is_not_null())
            .then(pl.col(q).list.last())
            .alias(f"{q}_division")
            for q in frame_cols
        ],
    )

    lineage_id, generation = assign_lineages(
        cells["id"].to_list(),
        cells["parent_id"].to_list(),
        cells["daughter_ids"].to_list(),
    )
    return cells.with_columns(
        lineage_id=pl.Series(lineage_id, dtype=pl.String),
        generation=pl.Series(generation, dtype=pl.Int64),
    )


def frame_quantities(cells: pl.DataFrame) -> list[str]:
    """Names of per-frame quantities (also the stems of the `_birth`/`_division` columns)."""
    fluorescence = [
        c for c in cells.columns if any(c.startswith(s + "_") for s in FL_STRUCTS)
    ]
    fluorescence = [c for c in fluorescence if not c.endswith(("_birth", "_division"))]
    return list(FRAME_LISTS.values()) + fluorescence


def frame_table(cells: pl.DataFrame) -> pl.DataFrame:
    """One row per cell per frame; per-cell quantities are repeated on each frame.

    `cycle_fraction` is time since birth over generation time (0 at birth, 1 at
    division), only for cells whose birth and division were both observed.
    """
    lists = ["frame", "abs_times_s", *frame_quantities(cells)]
    frames = cells.select(
        "experiment",
        "strain",
        "fov",
        "peak",
        "id",
        "lineage_id",
        "generation",
        *PER_CELL_QUANTITIES,
        full_cycle=pl.col("parent_id").is_not_null()
        & pl.col("daughter_ids").is_not_null(),
        birth_s=pl.col("abs_times_s").list.first(),
        division_s=pl.col("abs_division_time_s"),
        *lists,
    ).explode(lists)
    cycle_fraction = (pl.col("abs_times_s") - pl.col("birth_s")) / (
        pl.col("division_s") - pl.col("birth_s")
    )
    return frames.with_columns(
        time_h=pl.col("abs_times_s") / 3600,
        cycle_fraction=pl.when(pl.col("full_cycle")).then(cycle_fraction),
    ).drop("abs_times_s", "birth_s", "division_s")


AXIS_LABELS = {
    "length_um": "length (µm)",
    "width_um": "width (µm)",
    "area_um2": "area (µm²)",
    "volume_um3": "volume (µm³)",
    "elong_rate_per_hr": "elongation rate (h$^{-1}$)",
    "delta_um": "added length (µm)",
    "septum_position_fraction": "septum position (fraction of length)",
    "generation_time_min": "generation time (min)",
    "birth_time_h": "birth time (h)",
    "time_h": "time (h)",
    "lineage_time_h": "time since lineage start (h)",
    "cycle_fraction": "cell cycle fraction",
}
FL_LABELS = {
    "tot_fls": "total fluorescence {} (AU)",
    "area_avg_fl_px2": "fluorescence / area {} (AU/px²)",
    "vol_avg_fl_px3": "fluorescence / volume {} (AU/px³)",
}


def plain_label(label: str) -> str:
    """Axis label without matplotlib mathtext, for Bokeh."""
    return label.replace("$^{-1}$", "⁻¹")


def axis_label(name: str) -> str:
    """Axis label with units for a column name; KeyError for unknown names."""
    for event in ("birth", "division"):
        if name.endswith("_" + event):
            return axis_label(name.removesuffix("_" + event)).replace(
                " (", f" at {event} (", 1
            )
    if name in AXIS_LABELS:
        return AXIS_LABELS[name]
    for struct, template in FL_LABELS.items():
        if name.startswith(struct + "_"):
            return template.format(name.removeprefix(struct + "_"))
    raise KeyError(f"no axis label for column {name!r}")


def event_column(quantity: str, event: str) -> str:
    """Column holding `quantity` at `event`; cell-level scalars have no event."""
    return quantity if quantity in CELL_SCALARS else f"{quantity}_{event}"


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------


def center_and_band(
    values: NDArray, statistic: str, band: str
) -> tuple[float, float, float]:
    """(center, low, high): median or mean, with an IQR, ±SD or ±SEM band.

    The band is NaN for band="none".
    """
    center = np.median(values) if statistic == "median" else np.mean(values)
    if band == "IQR":
        low, high = np.percentile(values, [25, 75])
        return center, low, high
    if band == "none":
        return center, np.nan, np.nan
    spread = np.std(values, ddof=1)
    if band == "SEM":
        spread /= np.sqrt(len(values))
    return center, center - spread, center + spread


def binned_stat(
    x: NDArray, y: NDArray, edges: NDArray, statistic: str, band: str
) -> NDArray:
    """Rows (center, low, high) per bin of x; NaN where a bin has < MIN_PER_BIN points."""
    # Like np.histogram, the last bin includes its right edge.
    which = np.digitize(x, edges) - 1
    which[x == edges[-1]] = len(edges) - 2
    out = np.full((len(edges) - 1, 3), np.nan)
    for b in range(len(edges) - 1):
        in_bin = y[which == b]
        if len(in_bin) >= MIN_PER_BIN:
            out[b] = center_and_band(in_bin, statistic, band)
    return out


def drop_unplottable(
    df: pl.DataFrame, columns: list[str], log_columns: list[str]
) -> pl.DataFrame:
    """Drop rows with nulls or non-finite values in `columns`, or <= 0 in `log_columns`."""
    df = df.drop_nulls(columns).filter(
        pl.all_horizontal([pl.col(c).is_finite() for c in columns])
    )
    if log_columns:
        df = df.filter(pl.all_horizontal([pl.col(c) > 0 for c in log_columns]))
    return df


def color_map(names: list[str]) -> dict[str, tuple]:
    tab10 = matplotlib.colormaps["tab10"]
    return {name: tab10(i % 10) for i, name in enumerate(sorted(names))}


def invite_zero(ax: Axes) -> None:
    """Start each linear axis at 0 when the shown data are within one span of 0.

    Judged on the data, not the limits: matplotlib's margins would otherwise push
    an axis whose data start at 0 slightly below it.
    """
    for scale, (view_low, view_high), (data_low, data_high), set_lim in (
        (ax.get_xscale(), ax.get_xlim(), ax.dataLim.intervalx, ax.set_xlim),
        (ax.get_yscale(), ax.get_ylim(), ax.dataLim.intervaly, ax.set_ylim),
    ):
        if scale == "log":
            continue
        low, high = max(view_low, data_low), min(view_high, data_high)
        span = view_high - view_low
        if 0 <= low <= span:
            set_lim(0, view_high)
        elif 0 >= high >= -span:
            set_lim(view_low, 0)


def bokeh_range(
    low: float,
    high: float,
    log: bool,
    user_low: float | None,
    user_high: float | None,
) -> Range1d:
    """Axis range for data spanning [low, high], following the matplotlib plots:
    5% padding, 0 invited in on linear axes when within one span, user limits win.
    """
    if log:
        start, end = low / 1.1, high * 1.1
    else:
        pad = 0.05 * (high - low) if high > low else 0.5
        start, end = low - pad, high + pad
        span = end - start
        if 0 <= low <= span:
            start = 0.0
        elif 0 >= high >= -span:
            end = 0.0
    return Range1d(
        start if user_low is None else user_low, end if user_high is None else user_high
    )


def thin_ticks(axis: Axis) -> None:
    """On a linear axis with more than 4 labelled ticks, label every other one.

    The ticks in between stay as unlabelled minor ticks.
    """
    if axis.get_scale() == "log":
        return
    low, high = sorted(axis.get_view_interval())
    ticks = [t for t in axis.get_majorticklocs() if low <= t <= high]
    if len(ticks) <= 4:
        return
    step = ticks[1] - ticks[0]
    axis.set_major_locator(MultipleLocator(2 * step))
    axis.set_minor_locator(MultipleLocator(step))


def percentile_range(values: NDArray, clip_percent: float) -> tuple[float, float]:
    """Range leaving out `clip_percent` of the values at each end."""
    low, high = np.percentile(values, [clip_percent, 100 - clip_percent])
    return float(low), float(high)


def bin_edges(
    cells: pl.DataFrame,
    column: str,
    low: float,
    high: float,
    n_bins: int,
    log: bool,
) -> NDArray:
    """About `n_bins` bins over [low, high], log-spaced if `log`.

    Lengths and widths (µm) are measured in whole pixels, so linear bins narrower
    than a pixel, or misaligned with it, leave empty bins. For those columns the
    bin width is rounded up to whole pixels and edges fall halfway between pixel
    values.
    """
    if log:
        return np.geomspace(low, high, n_bins + 1)
    if not column.removesuffix("_birth").removesuffix("_division").endswith("_um"):
        return np.linspace(low, high, n_bins + 1)
    pixel_um = cells["pxl2um"].unique()
    assert len(pixel_um) == 1, f"mixed pixel sizes {pixel_um.to_list()}"
    pixel_um = pixel_um[0]
    width_um = max(np.ceil((high - low) / n_bins / pixel_um), 1) * pixel_um
    first_um = (np.round(low / pixel_um) - 0.5) * pixel_um
    return np.arange(first_um, high + width_um, width_um)


def n_cells(rows: pl.DataFrame) -> int:
    return rows.select("experiment", "id").n_unique()


# --------------------------------------------------------------------------
# Plot types
# --------------------------------------------------------------------------


class Plot(param.Parameterized):
    """Base: holds color_by and the fixed group colors; subclasses implement `plot`."""

    color_by = param.Selector(
        default="strain", objects=["strain", "experiment", "none"]
    )
    log_x = param.Boolean(False, precedence=9)
    log_y = param.Boolean(False, precedence=9)
    # Axis limits; blank is automatic.
    x_min = param.Number(None, allow_None=True)
    x_max = param.Number(None, allow_None=True)
    y_min = param.Number(None, allow_None=True)
    y_max = param.Number(None, allow_None=True)

    def __init__(self, all_cells: pl.DataFrame, **params: Any) -> None:
        super().__init__()
        self.set_data(all_cells)
        self.param.update(**params)

    def set_data(self, all_cells: pl.DataFrame) -> None:
        """Set selector options and group colors from the full loaded table."""
        self.colors = {
            "strain": color_map(all_cells["strain"].unique().to_list()),
            "experiment": color_map(all_cells["experiment"].unique().to_list()),
            "none": {"all": (0.2, 0.2, 0.2, 1.0)},
        }
        self.quantities = frame_quantities(all_cells)
        self.event_quantities = self.quantities + CELL_SCALARS
        self.strains = sorted(all_cells["strain"].unique().to_list())
        # Dropdowns show axis labels; the parameter values stay column names.
        for name in self.param:
            if name in ("quantity", "x_quantity", "y_quantity"):
                self.param[name].objects = {
                    axis_label(q): q for q in self.event_quantities
                }
            if name == "frame_quantity":
                self.param[name].objects = {
                    axis_label(q): q for q in self.quantities + PER_CELL_QUANTITIES
                }

    def groups(self, df: pl.DataFrame) -> Iterator[tuple[str, tuple, pl.DataFrame]]:
        """Yield (name, color, rows) for each color_by group present in df."""
        if self.color_by == "none":
            yield "all", self.colors["none"]["all"], df
            return
        for name, rows in sorted(df.group_by(self.color_by), key=lambda g: g[0][0]):
            yield name[0], self.colors[self.color_by][name[0]], rows

    def plot(self, cells: pl.DataFrame, frames: pl.DataFrame) -> Figure:
        raise NotImplementedError

    def finish_axes(self, ax: Axes, xlabel: str, ylabel: str, title: str) -> None:
        """Labels, minimal spines, log scales, zero invited in, then user limits."""
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=8)
        if self.log_x:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(LogFormatter())
        if self.log_y:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(LogFormatter())
        invite_zero(ax)
        ax.set_xlim(self.x_min, self.x_max)
        ax.set_ylim(self.y_min, self.y_max)
        thin_ticks(ax.xaxis)
        thin_ticks(ax.yaxis)


class StatPlot(Plot):
    statistic = param.Selector(default="median", objects=["median", "mean"])
    band = param.Selector(default="IQR", objects=["IQR", "SD", "SEM", "none"])

    def stat_label(self) -> str:
        if self.band == "none":
            return self.statistic
        if self.band == "IQR":
            return f"{self.statistic} with IQR"
        return f"{self.statistic} ± {self.band}"


class Histogram(Plot):
    """Distribution of one quantity at birth or division.

    The default x range leaves out clip_percent at each end. Density is cells per
    unit x divided by the group's full n, so each curve's area is the fraction of
    that group shown.
    """

    quantity = param.Selector(default="length_um", objects=["length_um"])
    event = param.Selector(default="birth", objects=["birth", "division"])
    bins = param.Integer(40, bounds=(5, 200))
    density = param.Boolean(True)
    clip_percent = param.Number(0.5, bounds=(0, 10))

    def plot(self, cells: pl.DataFrame, frames: pl.DataFrame) -> Figure:
        column = event_column(self.quantity, self.event)
        cells = drop_unplottable(cells, [column], [column] if self.log_x else [])
        values = cells[column].to_numpy()
        low, high = percentile_range(values, self.clip_percent)
        low = low if self.x_min is None else self.x_min
        high = high if self.x_max is None else self.x_max
        edges = bin_edges(cells, column, low, high, self.bins, self.log_x)

        fig = Figure(figsize=(4.8, 3.4))
        ax = fig.subplots()
        for name, color, rows in self.groups(cells):
            group_values = rows[column].to_numpy()
            counts, _ = np.histogram(group_values, edges)
            if self.density:
                counts = counts / (len(group_values) * np.diff(edges))
            ax.stairs(counts, edges, color=color, label=f"{name} (n={len(rows)})")
        self.finish_axes(
            ax,
            axis_label(column),
            "probability density" if self.density else "cells",
            "",
        )
        return fig


class Scatter(StatPlot):
    """One quantity against another, as a binned statistic over x.

    Each x bin is a marker whose area is proportional to its number of cells (one
    scale for all groups), over a shaded band. The default x axis leaves
    out clip_percent at each end, as does the y axis when points are shown; cells
    outside the x range are left out of the bins.
    """

    x_quantity = param.Selector(default="length_um", objects=["length_um"])
    x_event = param.Selector(default="birth", objects=["birth", "division"])
    y_quantity = param.Selector(default="length_um", objects=["length_um"])
    y_event = param.Selector(default="division", objects=["birth", "division"])
    n_bins = param.Integer(20, bounds=(3, 100))
    clip_percent = param.Number(0.5, bounds=(0, 10))
    show_points = param.Boolean(False)
    max_points = param.Integer(5000, bounds=(100, 100000))

    def plot(self, cells: pl.DataFrame, frames: pl.DataFrame) -> Figure:
        x_col = event_column(self.x_quantity, self.x_event)
        y_col = event_column(self.y_quantity, self.y_event)
        log_columns = [
            c for c, log in ((x_col, self.log_x), (y_col, self.log_y)) if log
        ]
        cells = drop_unplottable(cells, [x_col, y_col], log_columns)
        low, high = percentile_range(cells[x_col].to_numpy(), self.clip_percent)
        low = low if self.x_min is None else self.x_min
        high = high if self.x_max is None else self.x_max
        edges = bin_edges(cells, x_col, low, high, self.n_bins, self.log_x)
        centers = (
            np.sqrt(edges[:-1] * edges[1:])
            if self.log_x
            else (edges[:-1] + edges[1:]) / 2
        )
        rng = np.random.default_rng(0)
        groups = list(self.groups(cells))
        counts = {
            name: np.histogram(rows[x_col].to_numpy(), edges)[0]
            for name, _, rows in groups
        }
        max_count = max(c.max() for c in counts.values())
        max_area_pt2 = 80

        fig = Figure(figsize=(4.8, 3.4))
        ax = fig.subplots()
        for name, color, rows in groups:
            x, y = rows[x_col].to_numpy(), rows[y_col].to_numpy()
            if self.show_points:
                keep = rng.permutation(len(x))[: self.max_points]
                ax.plot(
                    x[keep], y[keep], ".", ms=2, alpha=0.2, color=color, rasterized=True
                )
            stat = binned_stat(x, y, edges, self.statistic, self.band)
            ax.plot(centers, stat[:, 0], color=color, lw=0.8, alpha=0.6)
            ax.fill_between(
                centers, stat[:, 1], stat[:, 2], color=color, alpha=0.2, lw=0
            )
            ax.scatter(
                centers,
                stat[:, 0],
                s=max_area_pt2 * counts[name] / max_count,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
            # Legend entry with a fixed marker size; sizes in the plot are counts.
            ax.plot([], [], "o", ms=5, color=color, label=f"{name} (n={len(rows)})")
        ax.set_xlim(edges[0], edges[-1])
        if self.show_points:
            ax.set_ylim(*percentile_range(cells[y_col].to_numpy(), self.clip_percent))
        self.finish_axes(
            ax,
            axis_label(x_col),
            axis_label(y_col),
            f"{self.stat_label()} per x bin, area ∝ cells",
        )
        return fig


class TimeCourse(StatPlot):
    """Shared machinery for the time-course plots.

    One point per frame. Frames, not hours, define the points because one
    frame's acquisition spans minutes across FOVs.
    """

    subtract_strain = param.Selector(default=None, objects=[None])

    def set_data(self, all_cells: pl.DataFrame) -> None:
        super().set_data(all_cells)
        self.param.subtract_strain.objects = [None, *self.strains]

    def time_course(
        self,
        df: pl.DataFrame,
        frame_col: str,
        time_col: str,
        value_col: str,
        what: str,
    ) -> Figure:
        """Statistic of `value_col` in each frame, one curve per group.

        Each frame is drawn at the mean `time_col` (h) of its rows.
        """
        if self.subtract_strain is not None and self.color_by != "strain":
            raise ValueError("subtract_strain requires color_by='strain'")
        if self.subtract_strain is not None and self.log_y:
            raise ValueError("subtract_strain gives differences; use a linear y axis")
        df = drop_unplottable(
            df, [frame_col, time_col, value_col], [value_col] if self.log_y else []
        )
        if len(df) == 0:
            raise ValueError("no cells to plot")
        # One bin per integer frame.
        frames = df[frame_col].to_numpy()
        edges = np.arange(frames.min(), frames.max() + 2) - 0.5
        rows_per_frame = np.histogram(frames, edges)[0]
        time_per_frame = np.histogram(frames, edges, weights=df[time_col].to_numpy())[0]
        with np.errstate(invalid="ignore"):
            frame_time_h = time_per_frame / rows_per_frame

        reference = 0.0
        ylabel = axis_label(value_col)
        if self.subtract_strain is not None:
            ref_rows = df.filter(pl.col("strain") == self.subtract_strain)
            if len(ref_rows) == 0:
                raise ValueError(
                    f"no rows for subtract_strain={self.subtract_strain!r}"
                )
            reference = binned_stat(
                ref_rows[frame_col].to_numpy(),
                ref_rows[value_col].to_numpy(),
                edges,
                self.statistic,
                "none",
            )[:, :1]
            ylabel = f"Δ {ylabel} relative to {self.subtract_strain}"

        fig = Figure(figsize=(4.8, 3.4))
        ax = fig.subplots()
        for name, color, rows in self.groups(df):
            stat = binned_stat(
                rows[frame_col].to_numpy(),
                rows[value_col].to_numpy(),
                edges,
                self.statistic,
                self.band,
            )
            stat = stat - reference
            ax.plot(
                frame_time_h,
                stat[:, 0],
                color=color,
                lw=1.5,
                label=f"{name} (n={n_cells(rows)})",
            )
            ax.fill_between(
                frame_time_h, stat[:, 1], stat[:, 2], color=color, alpha=0.2, lw=0
            )
        if self.subtract_strain is not None:
            ax.axhline(0, color="k", lw=0.5)
        self.finish_axes(
            ax,
            axis_label(time_col),
            ylabel,
            f"{self.stat_label()}, {what}",
        )
        return fig


class TimeCourseAlive(TimeCourse):
    """Statistic over all cells present in each frame."""

    frame_quantity = param.Selector(default="length_um", objects=["length_um"])

    def plot(self, cells: pl.DataFrame, frames: pl.DataFrame) -> Figure:
        return self.time_course(
            frames, "frame", "time_h", self.frame_quantity, "cells alive at t"
        )


class TimeCourseBorn(TimeCourse):
    quantity = param.Selector(default="length_um", objects=["length_um"])
    event = param.Selector(default="birth", objects=["birth", "division"])

    def plot(self, cells: pl.DataFrame, frames: pl.DataFrame) -> Figure:
        column = event_column(self.quantity, self.event)
        return self.time_course(
            cells, "birth_frame", "birth_time_h", column, "cells born at t"
        )


class Lineage(Plot):
    """Mother-cell lineage traces over time since each lineage's first frame.

    A lineage is kept when it spans at least `min_generations` cells and lies
    entirely within `lineage_window_h` (experiment time). Lineages are ordered
    by experiment and start time, and every `every_nth` one is drawn.
    """

    frame_quantity = param.Selector(default="length_um", objects=["length_um"])
    log_x = param.Boolean(False, precedence=-1)  # time since start is always linear
    min_generations = param.Integer(4, bounds=(2, None))
    lineage_window_h = param.Range(default=(0.0, 1.0), bounds=(0.0, 1.0))
    every_nth = param.Integer(1, bounds=(1, None))
    # The clicked trace's columns (experiment, lineage_id, fov, peak, ...); set by
    # the app, not a setting.
    selected = param.Dict(default=None, allow_None=True, precedence=-1)

    def set_data(self, all_cells: pl.DataFrame) -> None:
        super().set_data(all_cells)
        t_max = all_cells["abs_times_s"].list.max().max() / 3600
        self.param.lineage_window_h.bounds = (0.0, t_max)
        self.lineage_window_h = (0.0, t_max)

    def plot(self, cells: pl.DataFrame, frames: pl.DataFrame) -> BokehFigure:
        key = ["experiment", "lineage_id"]
        t0, t1 = self.lineage_window_h
        lineages = (
            frames.filter(pl.col("lineage_id").is_not_null())
            .group_by(key)
            .agg(
                pl.col("generation").n_unique().alias("n_generations"),
                pl.col("time_h").min().alias("start_h"),
                pl.col("time_h").max().alias("end_h"),
            )
            .filter(
                (pl.col("n_generations") >= self.min_generations)
                & (pl.col("start_h") >= t0)
                & (pl.col("end_h") <= t1)
            )
            .sort("experiment", "start_h", "lineage_id")
        )
        if len(lineages) == 0:
            raise ValueError("no lineages to plot")
        shown = lineages.gather_every(self.every_nth)
        lineage_frames = drop_unplottable(
            frames.join(shown, on=key),
            [self.frame_quantity],
            [self.frame_quantity] if self.log_y else [],
        ).with_columns(lineage_time_h=pl.col("time_h") - pl.col("start_h"))

        values = lineage_frames[self.frame_quantity]
        times = lineage_frames["lineage_time_h"]
        shown_note = "" if self.every_nth == 1 else f", every {self.every_nth}th shown"
        fig = BokehFigure(
            width=430,
            height=310,
            title=f"lineages of ≥{self.min_generations} cells{shown_note}",
            x_axis_label=plain_label(axis_label("lineage_time_h")),
            y_axis_label=plain_label(axis_label(self.frame_quantity)),
            y_axis_type="log" if self.log_y else "linear",
            x_range=bokeh_range(
                times.min(), times.max(), False, self.x_min, self.x_max
            ),
            y_range=bokeh_range(
                values.min(), values.max(), self.log_y, self.y_min, self.y_max
            ),
            tools="tap,box_zoom,wheel_zoom,reset",
            toolbar_location="above",
        )
        # One source for all traces, so a click selects one trace, not one per group.
        groups = []
        for name, color, rows in self.groups(lineage_frames):
            traces = (
                rows.sort("frame")
                .group_by([*key, "fov", "peak", "start_h"], maintain_order=True)
                .agg(
                    pl.col("lineage_time_h").alias("xs"),
                    pl.col(self.frame_quantity).alias("ys"),
                    pl.col("frame").alias("frames"),
                    pl.col("frame").min().alias("first_frame"),
                    pl.col("frame").max().alias("last_frame"),
                )
            )
            groups.append(
                traces.with_columns(
                    color=pl.lit(to_hex(color)),
                    group=pl.lit(f"{name} ({len(traces)})"),
                )
            )
        traces = fig.multi_line(
            xs="xs",
            ys="ys",
            source=ColumnDataSource(pl.concat(groups).to_dict(as_series=False)),
            line_color="color",
            line_width=0.7,
            line_alpha=0.5,
            selection_line_width=2.5,
            selection_line_alpha=1.0,
            nonselection_line_alpha=0.15,
            hover_line_color="black",
            hover_line_width=2,
            hover_line_alpha=1.0,
            legend_group="group",
        )
        fig.add_tools(HoverTool(renderers=[traces], tooltips=None))
        return fig


class CellCycle(StatPlot):
    """A per-frame quantity through the cell cycle, binned by cycle fraction or length.

    Each cell's frames are averaged within each bin first, so a cell counts once
    per bin. Cycle fraction needs observed birth and division, so it always uses
    only full cycles; for length that is optional. Against length, gray bands
    mark the interquartile ranges of birth and division length.
    """

    x_axis = param.Selector(
        default="cycle_fraction",
        objects={"cell cycle fraction": "cycle_fraction", "length": "length_um"},
    )
    frame_quantity = param.Selector(default="length_um", objects=["length_um"])
    full_cycles_only = param.Boolean(True)
    n_bins = param.Integer(20, bounds=(3, 100))
    clip_percent = param.Number(0.5, bounds=(0, 10))

    def plot(self, cells: pl.DataFrame, frames: pl.DataFrame) -> Figure:
        x_col, y_col = self.x_axis, self.frame_quantity
        full_cycles = self.full_cycles_only or x_col == "cycle_fraction"
        if full_cycles:
            frames = frames.filter(pl.col("full_cycle"))
        log_columns = [
            c for c, log in ((x_col, self.log_x), (y_col, self.log_y)) if log
        ]
        frames = drop_unplottable(frames, [x_col, y_col], log_columns)
        if len(frames) == 0:
            raise ValueError("no cells to plot")
        if x_col == "cycle_fraction":
            low, high = 0.0, 1.0
        else:
            low, high = percentile_range(frames[x_col].to_numpy(), self.clip_percent)
        low = low if self.x_min is None else self.x_min
        high = high if self.x_max is None else self.x_max
        edges = bin_edges(cells, x_col, low, high, self.n_bins, self.log_x)
        centers = (
            np.sqrt(edges[:-1] * edges[1:])
            if self.log_x
            else (edges[:-1] + edges[1:]) / 2
        )

        # One row per cell per bin; frames outside the edges drop out.
        bin_index = np.digitize(frames[x_col].to_numpy(), edges) - 1
        per_cell = (
            frames.with_columns(bin=pl.Series(bin_index))
            .filter(pl.col("bin").is_between(0, len(edges) - 2))
            .group_by("experiment", "strain", "id", "bin")
            .agg(pl.col(y_col).mean())
        )

        fig = Figure(figsize=(4.8, 3.4))
        ax = fig.subplots()
        for name, color, rows in self.groups(per_cell):
            bins = rows["bin"].to_numpy()
            values = rows[y_col].to_numpy()
            stat = np.full((len(centers), 3), np.nan)
            for b in range(len(centers)):
                in_bin = values[bins == b]
                if len(in_bin) >= MIN_PER_BIN:
                    stat[b] = center_and_band(in_bin, self.statistic, self.band)
            ax.plot(
                centers, stat[:, 0], color=color, label=f"{name} (n={n_cells(rows)})"
            )
            ax.fill_between(
                centers, stat[:, 1], stat[:, 2], color=color, alpha=0.2, lw=0
            )
        if x_col == "length_um":
            # Typical birth and division lengths (median and IQR over all cells shown).
            for event in ("birth", "division"):
                lengths_um = cells[f"length_um_{event}"].drop_nulls().to_numpy()
                q25, median, q75 = np.percentile(lengths_um, [25, 50, 75])
                ax.axvspan(q25, q75, color="0.9", lw=0, zorder=0)
                ax.axvline(median, ymax=0.9, color="0.7", lw=0.8, zorder=0)
                ax.text(
                    median,
                    0.98,
                    event,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="0.4",
                )
        ax.set_xlim(edges[0], edges[-1])
        self.finish_axes(
            ax,
            axis_label(x_col),
            axis_label(y_col),
            f"{self.stat_label()} per cell and bin, "
            f"{'full cycles' if full_cycles else 'all cells'}",
        )
        return fig


PLOT_TYPES: dict[str, type[Plot]] = {
    "Histogram": Histogram,
    "Scatter X vs Y": Scatter,
    "Time course, alive at t": TimeCourseAlive,
    "Time course, born at t": TimeCourseBorn,
    "Lineage": Lineage,
    "Within cell cycle": CellCycle,
}

# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------

ALL_TRAPS = "all traps"


def trap_label(experiment: str, fov: int, peak: int) -> str:
    return f"{experiment} xy{fov:03d} p{peak:04d}"


class Filters(param.Parameterized):
    """Sidebar state: which loaded cells and frames the plots see."""

    experiments = param.ListSelector(default=[], objects=[])
    strains = param.ListSelector(default=[], objects=[])
    time_range_h = param.Range(default=(0.0, 1.0), bounds=(0.0, 1.0))
    trap = param.Selector(default=ALL_TRAPS, objects=[ALL_TRAPS])

    def __init__(self, cells: pl.DataFrame, experiment_dirs: dict[str, Path]) -> None:
        """`experiment_dirs` maps experiment name to the folder holding `analysis/`."""
        super().__init__()
        self.cells = cells
        self.experiment_dirs = experiment_dirs
        self.frames = frame_table(cells)
        self.update_options()

    def add_cells(self, new_cells: pl.DataFrame, experiment_dir: Path) -> None:
        loaded = set(self.cells["experiment"])
        duplicate = loaded & set(new_cells["experiment"])
        assert not duplicate, f"experiment already loaded: {sorted(duplicate)}"
        (name,) = new_cells["experiment"].unique()
        self.experiment_dirs[name] = experiment_dir
        self.cells = pl.concat([self.cells, new_cells], how="diagonal")
        self.frames = pl.concat([self.frames, frame_table(new_cells)], how="diagonal")
        self.update_options()

    def update_options(self) -> None:
        """Offer everything loaded and select all of it."""
        experiments = sorted(self.cells["experiment"].unique())
        strains = sorted(self.cells["strain"].unique())
        t_max = float(self.cells["abs_times_s"].list.max().max()) / 3600
        traps = (
            self.cells.select("experiment", "fov", "peak")
            .unique()
            .sort("experiment", "fov", "peak")
            .iter_rows()
        )
        self.trap_ids = {trap_label(*t): t for t in traps}
        self.param.experiments.objects = experiments
        self.param.strains.objects = strains
        self.param.time_range_h.bounds = (0.0, t_max)
        self.param.trap.objects = [ALL_TRAPS, *self.trap_ids]
        self.param.update(
            experiments=experiments,
            strains=strains,
            time_range_h=(0.0, t_max),
            trap=ALL_TRAPS,
        )

    def filtered(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Cells and frames passing the sidebar filters (one trap if selected)."""
        t0, t1 = self.time_range_h
        keep = pl.col("experiment").is_in(self.experiments) & pl.col("strain").is_in(
            self.strains
        )
        if self.trap != ALL_TRAPS:
            experiment, fov, peak = self.trap_ids[self.trap]
            keep &= (
                (pl.col("experiment") == experiment)
                & (pl.col("fov") == fov)
                & (pl.col("peak") == peak)
            )
        cells = self.cells.filter(keep & pl.col("birth_time_h").is_between(t0, t1))
        frames = self.frames.filter(keep & pl.col("time_h").is_between(t0, t1))
        return cells, frames


# Matches the matplotlib plots as shown in a card: black 1 px axes, ~13 px text,
# no grid or frame, unboxed legend. AdaptiveTicker's num_minor_ticks counts
# intervals, so 2 gives one minor tick. The theme applies to the page's whole
# Bokeh document, which holds no other Bokeh plots.
# Workaround: Panel's page theme overrides styling set on the figure (gray axes
# at 10% alpha), so the styling is set as the pane's theme instead.
BOKEH_THEME = Theme(filename=Path(__file__).with_name("dashboard_theme.json"))

# Compact settings: smaller inputs and labels than Panel's defaults.
# Workaround: the theme's input heights come from more specific rules, hence
# !important.
COMPACT = [
    """
    .bk-input { min-height: 24px !important; height: 24px !important; font-size: 12px; }
    label, .bk-slider-title { font-size: 11px; margin: 0; }
    """
]

# Expand/collapse chevron on the right of card headers, pointing down when
# collapsed and up when expanded (Panel draws chevron-right / chevron-down).
CHEVRON = [
    """
    .card-header {
        flex-direction: row-reverse; justify-content: space-between; padding: 4px 8px;
    }
    .card-button { display: block !important; }
    .card-button svg { stroke: currentColor; }
    .icon-tabler-chevron-right { transform: rotate(90deg); }
    .icon-tabler-chevron-down { transform: rotate(180deg); }
    """
]


# The Plot parameters that a card edits as blank-for-automatic inputs.
LIMITS = ["x_min", "x_max", "y_min", "y_max"]


def without_units(label: str) -> str:
    return label.split(" (")[0]


def card_header(text: str) -> pn.pane.HTML:
    """Small bold card title (Panel's default card title is large)."""
    return pn.pane.HTML(
        text, margin=(0, 4), styles={"font-size": "12px", "font-weight": "bold"}
    )


def render(
    plot: Plot,
    filters: Filters,
    limit_inputs: dict[str, pn.widgets.FloatInput],
    header: pn.pane.HTML,
    marker: ColumnDataSource | None = None,
) -> pn.viewable.Viewable:
    """Draw `plot` on the filtered data; errors are shown in place of the figure.

    Blank limit inputs show the limits in use as greyed placeholders, and the card
    header names the axes, y vs x.
    """
    try:
        fig = plot.plot(*filters.filtered())
    except Exception as err:
        return pn.pane.Alert(f"{type(err).__name__}: {err}", alert_type="danger")
    if isinstance(plot, Lineage):
        assert marker is not None
        return render_lineage(plot, fig, limit_inputs, header, marker)
    ax = fig.axes[0]
    header.object = (
        f"{without_units(ax.get_ylabel())} vs {without_units(ax.get_xlabel())}"
    )
    for name, value in zip(LIMITS, [*ax.get_xlim(), *ax.get_ylim()]):
        limit_inputs[name].placeholder = f"{value:.3g}"
    # SVG stays sharp when scaled to the card; a PNG would blur some 1 px lines.
    return pn.pane.Matplotlib(fig, format="svg", tight=True, width=430)


def render_lineage(
    plot: Lineage,
    fig: BokehFigure,
    limit_inputs: dict[str, pn.widgets.FloatInput],
    header: pn.pane.HTML,
    marker: ColumnDataSource,
) -> pn.pane.Bokeh:
    """Lineage counterpart of `render`; clicking a trace sets `plot.selected`.

    `marker` is drawn on top as a single point; the lineage viewer moves it.
    """
    header.object = (
        f"{without_units(fig.yaxis[0].axis_label)} vs "
        f"{without_units(fig.xaxis[0].axis_label)}"
    )
    limits = [fig.x_range.start, fig.x_range.end, fig.y_range.start, fig.y_range.end]
    for name, value in zip(LIMITS, limits):
        limit_inputs[name].placeholder = f"{value:.3g}"

    source = fig.renderers[0].data_source
    keys = list(zip(source.data["experiment"], source.data["lineage_id"]))
    if plot.selected is not None:
        key = (plot.selected["experiment"], plot.selected["lineage_id"])
        if key in keys:
            source.selected.indices = [keys.index(key)]
        else:
            plot.selected = None

    def on_select(attr: str, old: list[int], new: list[int]) -> None:
        if not new:
            plot.selected = None
            return
        # A click on overlapping traces hits several; keep the first.
        if len(new) > 1:
            source.selected.indices = new[:1]
            return
        plot.selected = {
            k: v[new[0]] for k, v in source.data.items() if k not in ("color", "group")
        }

    source.selected.on_change("indices", on_select)
    fig.scatter("x", "y", source=marker, size=9, fill_color="black", line_color="white")
    return pn.pane.Bokeh(fig, theme=BOKEH_THEME)


@functools.lru_cache(maxsize=8)
def read_trap_stack(
    experiment_dir: Path, folder: str, fov: int, peak: int, suffix: str
) -> NDArray:
    """One trap's TYX stack from `analysis/<folder>`; `suffix` may be a glob (`seg_*`).

    Stack index t is the frame counted from the experiment's first acquisition.
    Exactly one file must match.
    """
    pattern = f"*_xy{fov:03d}_p{peak:04d}_{suffix}.tif"
    matches = sorted((experiment_dir / "analysis" / folder).glob(pattern))
    assert len(matches) == 1, f"{experiment_dir}/analysis/{folder}/{pattern}: {matches}"
    return tifffile.imread(matches[0])


def auto_contrast(stack: NDArray, bright: NDArray | None = None) -> tuple[float, float]:
    """The stack's 1st and 99.5th intensity percentiles.

    With a `bright` mask, the upper percentile is taken over the masked pixels only.
    """
    low = np.percentile(stack, 1)
    high = np.percentile(stack if bright is None else stack[bright], 99.5)
    return float(low), float(high)


OUTLINE_RGB = (0.3, 0.75, 1.0)  # every segmented cell
LINEAGE_RGB = (1.0, 0.8, 0.0)  # the selected lineage and the current frame


def trap_strip(
    phase: NDArray | None,
    fluorescence: NDArray | None,
    seg: NDArray,
    stack_indices: list[int],
    highlight: dict[int, int],
    current: int,
    scale: int = 2,
) -> NDArray:
    """RGB uint8 image of trap frames side by side, closed end at the top.

    `phase` (gray) and `fluorescence` (green, added on top): TYX stacks already
    scaled to [0, 1]; at least one is given. All cells are outlined in blue;
    `highlight` maps stack index to the label outlined in yellow. A yellow bar
    marks the `current` frame.
    """
    gap_px = 1
    tiles = []
    for t in stack_indices:
        rgb = np.zeros((*seg[t].shape, 3))
        if phase is not None:
            rgb[:] = phase[t][..., np.newaxis]
        if fluorescence is not None:
            rgb[..., 1] = np.clip(rgb[..., 1] + fluorescence[t], 0, 1)
        rgb[find_boundaries(seg[t], mode="inner")] = OUTLINE_RGB
        if t in highlight:
            cell = seg[t] == highlight[t]
            rgb[find_boundaries(cell, mode="inner") & cell] = LINEAGE_RGB
        width = rgb.shape[1]
        bar = np.ones((3, width, 3)) * (LINEAGE_RGB if t == current else 1.0)
        tile = np.concatenate([bar, np.ones((1, width, 3)), rgb])
        tiles += [tile, np.ones((tile.shape[0], gap_px, 3))]
    strip = np.concatenate(tiles[:-1], axis=1)
    strip = strip.repeat(scale, axis=0).repeat(scale, axis=1)
    return (strip * 255).astype(np.uint8)


class LineageViewer:
    """Frame player over the selected lineage's trap, kept beside the lineage plot.

    Shows `n_frames` consecutive frames centred on the player's frame, with the
    lineage's cell outlined, and moves `marker` to that frame on the trace.

    Contrast bounds (raw intensity) apply to the fluorescence channel when one
    is shown, else to phase. They follow each trap's own range until fixed;
    fixed bounds then hold for every lineage opened in this viewer.
    """

    n_frames = 7

    def __init__(self, filters: Filters, marker: ColumnDataSource) -> None:
        self.filters = filters
        self.marker = marker
        self.selected: dict | None = None
        # Image choice label -> (show phase, fluorescence channel shown, if any).
        self.image_select = pn.widgets.Select(
            name="Image",
            options={"phase": (True, None)},
            width=130,
            stylesheets=COMPACT,
        )
        self.player = self.new_player(0, 1)
        self.image = pn.pane.PNG(None, margin=(0, 0))
        self.contrast = {
            bound: pn.widgets.FloatInput(
                name=f"Contrast {bound}", width=95, margin=(0, 5), stylesheets=COMPACT
            )
            for bound in ("min", "max")
        }
        self.fix_contrast = pn.widgets.Checkbox(name="Fix contrast", margin=(20, 5))
        # Bounds per channel, kept while fix_contrast is on.
        self.fixed: dict[str, tuple[float, float]] = {}
        self.showing_bounds = False
        # The selected lineage's trap, set by `show`: segmentation cropped to
        # `n_rows` rows, raw stacks and their auto bounds by channel name, and the
        # lineage's label in each frame.
        self.trap: tuple[Path, int, int] | None = None
        self.n_rows = 0
        self.seg: NDArray | None = None
        self.stacks: dict[str, NDArray] = {}
        self.auto_bounds: dict[str, tuple[float, float]] = {}
        self.highlight: dict[int, int] = {}
        self.controls = pn.Row(self.player, self.image_select)
        self.layout = pn.Column(
            self.controls,
            pn.Row(*self.contrast.values(), self.fix_contrast),
            self.image,
            visible=False,
        )
        self.image_select.param.watch(lambda _: self.draw(), "value")
        for widget in self.contrast.values():
            widget.param.watch(self.on_contrast_typed, "value")
        self.fix_contrast.param.watch(self.on_fix_toggled, "value")

    def on_contrast_typed(self, event: param.parameterized.Event) -> None:
        if self.showing_bounds or self.selected is None:
            return
        self.fixed[self.contrast_channel()] = (
            self.contrast["min"].value,
            self.contrast["max"].value,
        )
        if self.fix_contrast.value:
            self.draw()
        else:
            self.fix_contrast.value = True  # redraws

    def on_fix_toggled(self, event: param.parameterized.Event) -> None:
        if not event.new:
            self.fixed.clear()
        self.draw()

    def contrast_channel(self) -> str:
        _, fluorescence = self.image_select.value
        return fluorescence or "phase"

    def bounds(self, name: str) -> tuple[float, float]:
        if name in self.fixed:
            return self.fixed[name]
        bounds = self.auto_bounds[name]
        if self.fix_contrast.value:
            self.fixed[name] = bounds
        return bounds

    def scaled(self, name: str) -> NDArray:
        stack = self.stack(name)  # loads the stack and its auto bounds
        low, high = self.bounds(name)
        return np.clip((stack - low) / (high - low), 0, 1)

    def new_player(self, first_frame: int, last_frame: int) -> pn.widgets.Player:
        # Workaround: the browser ignores later changes to a Player's start and
        # end, so each lineage gets a fresh widget.
        player = pn.widgets.Player(
            start=first_frame,
            end=last_frame,
            value=first_frame,
            interval=300,
            loop_policy="loop",
            show_loop_controls=False,
            width=300,
            height=60,
        )
        player.param.watch(lambda _: self.draw(), "value")
        return player

    def show(self, selected: dict | None) -> None:
        self.selected = selected
        if selected is None:
            self.layout.visible = False
            self.marker.data = {"x": [], "y": []}
            return
        experiment_dir = self.filters.experiment_dirs[selected["experiment"]]
        trap = (experiment_dir, selected["fov"], selected["peak"])
        seg = read_trap_stack(trap[0], "segmented", *trap[1:], "seg_*")
        # Below the lowest segmented pixel there is only empty channel.
        self.n_rows = min(np.nonzero(seg.any(axis=(0, 2)))[0].max() + 15, seg.shape[1])
        self.seg = seg[:, : self.n_rows]
        self.trap = trap
        self.stacks = {}
        self.auto_bounds = {}
        # The lineage's cells; stack index is the frame.
        cells = (
            self.filters.cells.filter(
                (pl.col("experiment") == selected["experiment"])
                & (pl.col("lineage_id") == selected["lineage_id"])
            )
            .select("frame", "labels")
            .explode("frame", "labels")
        )
        self.highlight = dict(zip(cells["frame"], cells["labels"]))
        assert selected["last_frame"] < len(seg), (
            f"lineage reaches frame {selected['last_frame']} but the segmentation "
            f"stack has {len(seg)} frames"
        )
        prefix = f"_xy{trap[1]:03d}_p{trap[2]:04d}_"
        fluorescence = sorted(
            p.stem.split(prefix)[1]
            for p in (experiment_dir / "analysis" / "subtracted").glob(
                f"*{prefix}sub_c*.tif"
            )
            if not p.stem.endswith("sub_c1")
        )
        self.image_select.options = {
            "phase": (True, None),
            **{f: (False, f) for f in fluorescence},
            **{f"phase + {f}": (True, f) for f in fluorescence},
        }
        self.player = self.new_player(selected["first_frame"], selected["last_frame"])
        self.controls[0] = self.player
        self.layout.visible = True
        self.draw()

    def stack(self, name: str) -> NDArray:
        """Cropped raw stack, "phase" or a subtracted channel like "sub_c2"."""
        if name not in self.stacks:
            experiment_dir, fov, peak = self.trap
            if name == "phase":
                raw = read_trap_stack(experiment_dir, "channels", fov, peak, "c1")
                stack = raw[:, : self.n_rows].astype(float)
                self.auto_bounds[name] = auto_contrast(stack)
            else:
                raw = read_trap_stack(experiment_dir, "subtracted", fov, peak, name)
                stack = raw[:, : self.n_rows].astype(float)
                # Scaled to the cells: the channel mouth can be far brighter.
                self.auto_bounds[name] = auto_contrast(stack, self.seg > 0)
            self.stacks[name] = stack
        return self.stacks[name]

    def draw(self) -> None:
        if self.selected is None:
            return
        current = self.player.value  # frame = stack index
        n_stack = len(self.seg)
        first = max(0, min(current - self.n_frames // 2, n_stack - self.n_frames))
        stack_indices = list(range(first, min(first + self.n_frames, n_stack)))
        show_phase, fluorescence = self.image_select.value
        strip = trap_strip(
            self.scaled("phase") if show_phase else None,
            self.scaled(fluorescence) if fluorescence else None,
            self.seg,
            stack_indices,
            self.highlight,
            current,
        )
        low, high = self.bounds(self.contrast_channel())
        self.showing_bounds = True
        self.contrast["min"].value = round(low, 1)
        self.contrast["max"].value = round(high, 1)
        self.showing_bounds = False
        buffer = io.BytesIO()
        Image.fromarray(strip).save(buffer, format="PNG")
        self.image.object = buffer.getvalue()

        frames = self.selected["frames"]
        if current in frames:
            i = frames.index(current)
            self.marker.data = {
                "x": [self.selected["xs"][i]],
                "y": [self.selected["ys"][i]],
            }
        else:
            self.marker.data = {"x": [], "y": []}


def describe_selection(selected: dict | None) -> str:
    if selected is None:
        return "Click a trace to pick a lineage."
    return (
        f"Lineage {selected['lineage_id']}: "
        f"{trap_label(selected['experiment'], selected['fov'], selected['peak'])}, "
        f"frames {selected['first_frame']}–{selected['last_frame']}, "
        f"starts {selected['start_h']:.2f} h"
    )


def plot_card(plot: Plot, filters: Filters, remove: pn.widgets.Button) -> pn.Card:
    """Figure that re-renders on any change, with the plot's settings folded below."""
    names = [
        n
        for n in plot.param
        if n not in ("name", *LIMITS) and (plot.param[n].precedence or 0) >= 0
    ]
    widget_specs = {
        n: {"width": 200, "margin": (0, 5), "stylesheets": COMPACT} for n in names
    }
    for n in names:
        if isinstance(plot.param[n], param.Integer):
            widget_specs[n]["type"] = pn.widgets.IntInput
    widgets = pn.Param(plot, parameters=names, show_name=False, widgets=widget_specs)
    limit_inputs = {
        n: pn.widgets.FloatInput.from_param(
            plot.param[n], width=95, margin=(0, 5), stylesheets=COMPACT
        )
        for n in LIMITS
    }
    deps = {n: plot.param[n] for n in [*names, *LIMITS]}
    deps |= {n: filters.param[n] for n in filters.param if n != "name"}
    settings = pn.Card(
        pn.GridBox(*widgets.layout, ncols=2),
        pn.Row(*limit_inputs.values()),
        remove,
        header=card_header("Settings"),
        collapsed=True,
        width=440,
        stylesheets=CHEVRON,
    )
    header = card_header("")
    marker = ColumnDataSource({"x": [], "y": []}) if isinstance(plot, Lineage) else None
    figure = pn.bind(
        lambda **_: render(plot, filters, limit_inputs, header, marker), **deps
    )
    contents = [figure]
    if isinstance(plot, Lineage):
        viewer = LineageViewer(filters, marker)
        plot.param.watch(lambda event: viewer.show(event.new), "selected")
        contents += [
            pn.pane.Markdown(
                pn.bind(describe_selection, plot.param.selected),
                margin=(0, 10),
                styles={"font-size": "12px"},
            ),
            viewer.layout,
        ]
    return pn.Card(
        *contents, settings, header=header, width=460, margin=8, stylesheets=CHEVRON
    )


def build_app(
    cells: pl.DataFrame, experiment_dirs: dict[str, Path]
) -> pn.template.FastListTemplate:
    filters = Filters(cells, dict(experiment_dirs))

    path_input = pn.widgets.TextInput(
        name="Add cell table", placeholder="path to celldf.json / .parquet"
    )
    add_table = pn.widgets.Button(name="Add", button_type="primary")
    load_message = pn.pane.Alert("", alert_type="danger", visible=False)
    plot_select = pn.widgets.Select(name="Plot type", options=list(PLOT_TYPES))
    add_plot = pn.widgets.Button(name="Add plot", button_type="primary")
    cards = pn.FlexBox()
    plots: list[Plot] = []

    def on_add_table(_: object) -> None:
        try:
            path = Path(path_input.value)
            new_cells = load_cells(path)
            # Plots must know the new strains and experiments before they re-render.
            with param.parameterized.batch_call_watchers(filters):
                filters.add_cells(new_cells, path.parent)
                for plot in plots:
                    plot.set_data(filters.cells)
        except Exception as err:
            load_message.object = f"{type(err).__name__}: {err}"
            load_message.visible = True
            return
        load_message.visible = False

    def on_add_plot(_: object) -> None:
        plot = PLOT_TYPES[plot_select.value](filters.cells)
        remove = pn.widgets.Button(name="Remove", button_type="light", width=80)
        card = plot_card(plot, filters, remove)
        plots.append(plot)

        def on_remove(_: object) -> None:
            plots.remove(plot)
            cards.remove(card)

        remove.on_click(on_remove)
        cards.append(card)

    add_table.on_click(on_add_table)
    add_plot.on_click(on_add_plot)

    filter_widgets = pn.Param(
        filters,
        parameters=["experiments", "strains", "time_range_h", "trap"],
        widgets={
            "experiments": pn.widgets.MultiChoice,
            "strains": pn.widgets.MultiChoice,
            "time_range_h": pn.widgets.RangeSlider,
        },
        show_name=False,
    )
    return pn.template.FastListTemplate(
        title="Mother machine cells",
        sidebar=[path_input, add_table, load_message, filter_widgets],
        main=[pn.Row(plot_select, add_plot), cards],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="HOST:PORT",
        help="also serve browsers that open http://HOST:PORT (repeatable); no login",
    )
    args = parser.parse_args()
    names = [p.parent.name for p in args.paths]
    assert len(set(names)) == len(names), f"experiment names not unique: {names}"
    cells = pl.concat([load_cells(p) for p in args.paths], how="diagonal")
    experiment_dirs = {p.parent.name: p.parent for p in args.paths}
    pn.serve(
        lambda: build_app(cells, experiment_dirs),
        port=args.port,
        address="0.0.0.0" if args.allow_origin else "localhost",
        allow_websocket_origin=[f"localhost:{args.port}", *args.allow_origin],
        show=False,
    )


if __name__ == "__main__":
    main()
