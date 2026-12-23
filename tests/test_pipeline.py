"""Regression testing. Re-runs the analysis pipeline from a history.json and compares the results to a template.

Usage: pytest tests/test_pipeline.py                (all templates and steps)
       pytest tests/test_pipeline.py -k CropTraps   (one step)

A template is an analysis folder in tests/data/<template>/: inputs, history.json,
the outputs of every step, and analysis/specs.yaml from channel picking.
Each step recorded in history.json is tested as follows:

1. Copy the template into tests/last_run/<template>/<step>/ without that step's outputs.
2. Re-run the step with the parameters of its last history.json entry (Omnipose uses this
   machine's default backend and worker count instead).
3. Compare the new outputs with the template's.
4. Delete the run folder if it matches, otherwise keep it for inspection.

The specs test guards analysis/specs.yaml, the one manual input. See the comment above it.

If an output change is deliberate, regenerate the template: re-run the pipeline in napari
on the template's inputs, from the changed step onward, since later steps usually change too.
The template's history.json records the parameters used, so the run can be replicated.
"""

import importlib
import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import tifffile
import yaml

from napari_mm3._deriving_widgets import ez_deserialize

DATA_DIR = Path(__file__).parent / "data"
LAST_RUN_DIR = Path(__file__).parent / "last_run"
FLOAT_REL_TOL = 1e-6
# U-Net masks: largest allowed fraction of pixels per file where (label > 0) differs.
UNET_MASK_MAX_DIFF_FRACTION = 1e-3
# Omnipose labels: most pixels per file whose label may differ. The templates were made on
# a CPU, and a GPU moves the odd outline by one pixel. A split, merged or missed cell
# changes many more pixels than this, so it still fails.
OMNIPOSE_MAX_DIFF_PIXELS = 3
# Report truncation: files or differences listed per problem line, and problem lines per test.
MAX_LISTED_ITEMS = 10
MAX_LISTED_PROBLEMS = 30

# Each step's class name in history.json, with its module, the function that runs it,
# and its output globs relative to the template folder.
STEPS = {
    "TIFFExport": (
        "_tiff_converter",
        "nd2ToTIFF",
        ["TIFF/*", "analysis/timetable.json"],
    ),
    "CropTraps": (
        "crop_traps",
        "compile",
        [
            "analysis/channels/*",
            "analysis/channel_masks.yaml",
            "analysis/crosscorrs.json",
            "analysis/crosscorrs.pkl",
        ],
    ),
    "SubtractBackground": (
        "subtract_background",
        "subtract",
        ["analysis/empties/*", "analysis/subtracted/*"],
    ),
    "SegmentUnet": ("segment_unet", "segmentUNet", ["analysis/segmented/*seg_unet*"]),
    "SegmentOtsu": ("segment_otsu", "segmentOTSU", ["analysis/segmented/*seg_otsu*"]),
    "SegmentOmnipose": (
        "segment_omnipose",
        "segment_omnipose",
        ["analysis/segmented/*seg_omnipose*"],
    ),
    "Track": ("track", "track_cells", ["analysis/cell_data/*", "analysis/tracks/*"]),
}

IGNORED_SUFFIXES = frozenset({".pkl", ".pickle"})
IGNORED_NAMES = frozenset({"history.json", ".DS_Store"})


def matching_files(root: Path, globs: list[str]) -> set[Path]:
    """Return relative paths of files under root matching any of the globs."""
    paths = set()
    for pattern in globs:
        for path in root.glob(pattern):
            if path.is_file():
                paths.add(path.relative_to(root))
    return paths


def outputs_to_compare(
    root: Path,
    globs: list[str],
    ignored_suffixes: frozenset[str] = IGNORED_SUFFIXES,
    ignored_names: frozenset[str] = IGNORED_NAMES,
) -> set[Path]:
    """Return relative paths of step outputs under root that get compared.

    Files with a suffix in ignored_suffixes or a name in ignored_names are skipped.
    """
    paths = set()
    for path in matching_files(root, globs):
        if path.suffix not in ignored_suffixes and path.name not in ignored_names:
            paths.add(path)
    return paths


def last_history_entry(template_dir: Path, step: str) -> tuple[dict, dict, dict]:
    """Return (in_paths, run_params, out_paths) dicts from the step's last history.json entry."""
    history = json.loads((template_dir / "history.json").read_text())
    entries = [entry for entry in history if entry[0] == step]
    _, _, in_dict, run_dict, out_dict = entries[-1]
    return in_dict, run_dict, out_dict


def template_step_params(
    data_dir: Path = DATA_DIR,
    steps: dict[str, tuple[str, str, list[str]]] = STEPS,
) -> list[pytest.ParameterSet]:
    """Return a pytest param for each of the steps recorded in each template's history.json.

    Returns a single skipped param if data_dir has no templates.
    """
    history_paths = sorted(data_dir.glob("*/history.json"))
    if not history_paths:
        reason = f"No templates in {data_dir}. Create tests/data, or symlink it to a folder of templates."
        return [pytest.param(None, None, marks=pytest.mark.skip(reason=reason))]

    params = []
    for history_path in history_paths:
        template = history_path.parent.name
        history = json.loads(history_path.read_text())
        recorded_steps = {entry[0] for entry in history}
        for step in steps:
            if step in recorded_steps:
                params.append(pytest.param(template, step, id=f"{template}-{step}"))
    return params


def templates_with_specs(data_dir: Path = DATA_DIR) -> list[str | pytest.ParameterSet]:
    """Return names of templates in data_dir that have analysis/specs.yaml.

    Returns a single skipped param if there are none.
    """
    templates = []
    for specs_path in sorted(data_dir.glob("*/analysis/specs.yaml")):
        templates.append(specs_path.parent.parent.name)
    if not templates:
        reason = f"No templates with analysis/specs.yaml in {data_dir}."
        return [pytest.param(None, marks=pytest.mark.skip(reason=reason))]
    return templates


def diff_tree(
    template_node: object,
    new_node: object,
    path: str = "",
    rel_tol: float = FLOAT_REL_TOL,
) -> list[str]:
    """Return differences between two loaded yaml/json trees, e.g. "/1/52/cc_avg: 0.98 -> 0.97".

    Floats match within relative tolerance rel_tol, and two NaNs count as equal.
    """
    if isinstance(template_node, dict) and isinstance(new_node, dict):
        diffs = []
        for key in sorted(template_node.keys() | new_node.keys(), key=str):
            if key not in new_node:
                diffs.append(f"{path}/{key}: missing")
            elif key not in template_node:
                diffs.append(f"{path}/{key}: extra")
            else:
                diffs += diff_tree(
                    template_node[key], new_node[key], f"{path}/{key}", rel_tol
                )
        return diffs

    if isinstance(template_node, list) and isinstance(new_node, list):
        if len(template_node) != len(new_node):
            return [f"{path}: length {len(template_node)} -> {len(new_node)}"]
        diffs = []
        for i in range(len(template_node)):
            diffs += diff_tree(template_node[i], new_node[i], f"{path}[{i}]", rel_tol)
        return diffs

    if isinstance(template_node, float) and isinstance(new_node, float):
        both_nan = math.isnan(template_node) and math.isnan(new_node)
        if both_nan or math.isclose(template_node, new_node, rel_tol=rel_tol):
            return []
        return [f"{path}: {template_node!r} -> {new_node!r}"]

    if type(template_node) is type(new_node) and template_node == new_node:
        return []
    return [f"{path}: {template_node!r} -> {new_node!r}"]


def diff_tif(
    template_path: Path,
    new_path: Path,
    step: str,
    unet_mask_max_diff_fraction: float = UNET_MASK_MAX_DIFF_FRACTION,
    omnipose_max_diff_pixels: int = OMNIPOSE_MAX_DIFF_PIXELS,
) -> list[str]:
    """Return differences between two TIFFs (empty if they match).

    Images must be identical, except SegmentUnet masks, whose foreground may differ
    in up to a fraction unet_mask_max_diff_fraction of pixels, and SegmentOmnipose labels,
    which may differ at up to omnipose_max_diff_pixels pixels.
    """
    template_image = tifffile.imread(template_path)
    new_image = tifffile.imread(new_path)
    if (
        template_image.shape != new_image.shape
        or template_image.dtype != new_image.dtype
    ):
        return [
            f"shape/dtype {template_image.shape} {template_image.dtype} "
            f"-> {new_image.shape} {new_image.dtype}"
        ]

    if step == "SegmentUnet":
        n_diff = int(np.count_nonzero((template_image > 0) != (new_image > 0)))
        diff_fraction = n_diff / template_image.size
        if diff_fraction > unet_mask_max_diff_fraction:
            return [
                f"mask differs at {n_diff} of {template_image.size} pixels "
                f"({diff_fraction:.2e} > {unet_mask_max_diff_fraction:.0e})"
            ]
        return []

    n_diff = int(np.count_nonzero(template_image != new_image))
    max_diff_pixels = omnipose_max_diff_pixels if step == "SegmentOmnipose" else 0
    if n_diff <= max_diff_pixels:
        return []
    max_abs_diff = np.max(
        np.abs(template_image.astype(np.float64) - new_image.astype(np.float64))
    )
    return [
        f"{n_diff} of {template_image.size} pixels differ, max abs diff {max_abs_diff:g}"
    ]


def diff_file(template_path: Path, new_path: Path, step: str) -> list[str]:
    """Return differences between two output files (empty if they match)."""
    if template_path.suffix == ".tif":
        return diff_tif(template_path, new_path, step)
    if template_path.suffix == ".yaml":
        return diff_tree(
            yaml.safe_load(template_path.read_text()),
            yaml.safe_load(new_path.read_text()),
        )
    if template_path.suffix == ".json":
        return diff_tree(
            json.loads(template_path.read_text()), json.loads(new_path.read_text())
        )
    if template_path.read_bytes() == new_path.read_bytes():
        return []
    return ["bytes differ"]


def join_truncated(items: list[str], max_items: int = MAX_LISTED_ITEMS) -> str:
    """Return items joined with "; ", showing at most max_items and a count of the rest."""
    text = "; ".join(items[:max_items])
    if len(items) > max_items:
        text += f"; ... ({len(items) - max_items} more)"
    return text


@pytest.mark.parametrize("template, step", template_step_params())
def test_step_reproduces_template(
    template: str, step: str, monkeypatch: pytest.MonkeyPatch
):
    """Main regression test.

    The pipeline runs TIFFExport, CropTraps, channel picking (manual, see the specs test below),
    SubtractBackground, SegmentOtsu/SegmentUnet/SegmentOmnipose and Track. Each step re-runs
    from the template's own inputs, so a failure points at that step alone.
    """
    module_name, function_name, globs = STEPS[step]
    module = importlib.import_module(f"napari_mm3.{module_name}")
    if step == "SegmentUnet" and not module.InPaths().model_file.exists():
        pytest.skip(f"Default U-Net model not found: {module.InPaths().model_file}")
    if step == "SegmentOmnipose":
        if importlib.util.find_spec("cellpose_omni") is None:
            pytest.skip("omnipose is not installed")
        if not module.InPaths().model_file.exists():
            pytest.skip(
                f"Default Omnipose model not found: {module.InPaths().model_file}"
            )

    # 1. Copy the template without this step's outputs.
    template_dir = DATA_DIR / template
    run_dir = LAST_RUN_DIR / template / step
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    step_outputs = matching_files(template_dir, globs)
    for src in template_dir.rglob("*"):
        rel = src.relative_to(template_dir)
        if src.is_dir() or rel in step_outputs:
            continue
        dst = run_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        # .nd2 files can be tens of GB and are only read, so link instead of copying.
        if src.suffix == ".nd2":
            dst.symlink_to(src.resolve())
        else:
            shutil.copy2(src, dst)

    # 2. Re-run the step with the parameters of its last history entry.
    monkeypatch.chdir(run_dir)
    in_dict, run_dict, out_dict = last_history_entry(template_dir, step)
    in_paths = ez_deserialize(in_dict, module.InPaths())
    run_params = ez_deserialize(run_dict, module.gen_default_run_params(in_paths))
    out_paths = ez_deserialize(out_dict, module.OutPaths())
    if step == "SegmentOmnipose":
        # Test the backend people get by default on this machine, not the recorded one.
        run_params.backend = module.DEFAULT_BACKEND
        run_params.num_analyzers = module.DEFAULT_NUM_WORKERS
    step_function = getattr(module, function_name)
    step_function(in_paths, run_params, out_paths)

    # 3. Compare outputs.
    template_files = outputs_to_compare(template_dir, globs)
    new_files = outputs_to_compare(run_dir, globs)
    problems = []
    missing = sorted(str(path) for path in template_files - new_files)
    extra = sorted(str(path) for path in new_files - template_files)
    if missing:
        problems.append(
            f"{len(missing)} files in the template were not produced: {join_truncated(missing)}"
        )
    if extra:
        problems.append(
            f"{len(extra)} files were produced that are not in the template: {join_truncated(extra)}"
        )
    for rel in sorted(template_files & new_files):
        diffs = diff_file(template_dir / rel, run_dir / rel, step)
        if diffs:
            problems.append(
                f"{rel}: {len(diffs)} difference(s): {join_truncated(diffs)}"
            )

    # 4. Delete the run if it matches, otherwise keep it and fail.
    if not problems:
        shutil.rmtree(run_dir)
        if not any(run_dir.parent.iterdir()):
            run_dir.parent.rmdir()
        return

    shown = problems[:MAX_LISTED_PROBLEMS]
    if len(problems) > MAX_LISTED_PROBLEMS:
        shown.append(f"... ({len(problems) - MAX_LISTED_PROBLEMS} more)")
    pytest.fail(
        f"{step} outputs for template '{template}' differ ({len(problems)} problem(s)).\n"
        "If the change is deliberate, regenerate the template (see the module docstring).\n"
        f"New outputs are in {run_dir}\n  " + "\n  ".join(shown),
        pytrace=False,
    )


# Channel picking is manual. analysis/specs.yaml records, for every FOV and peak (channel)
# in channel_masks.yaml, whether it holds cells (1), is empty (0, used as the background
# for subtraction), or is ignored (-1). The tests can't regenerate it, so each template
# stores it as an input to SubtractBackground and later steps.
#
# When a template is regenerated with a changed CropTraps output, channel_masks.yaml can
# gain, lose or renumber peaks. Unless channel picking is redone too, specs.yaml goes stale.
# test_specs_match_channel_masks catches that.


@pytest.mark.parametrize("template", templates_with_specs())
def test_specs_match_channel_masks(template: str):
    """Check that specs.yaml and channel_masks.yaml have the same FOVs and peaks."""
    analysis_dir = DATA_DIR / template / "analysis"
    specs = yaml.safe_load((analysis_dir / "specs.yaml").read_text())
    channel_masks = yaml.safe_load((analysis_dir / "channel_masks.yaml").read_text())
    spec_peaks = {fov: set(peaks) for fov, peaks in specs.items()}
    mask_peaks = {fov: set(peaks) for fov, peaks in channel_masks.items()}

    problems = []
    for fov in sorted(spec_peaks.keys() | mask_peaks.keys()):
        if fov not in mask_peaks:
            problems.append(f"FOV {fov}: in specs.yaml only")
        elif fov not in spec_peaks:
            problems.append(f"FOV {fov}: in channel_masks.yaml only")
        elif spec_peaks[fov] != mask_peaks[fov]:
            problems.append(
                f"FOV {fov}: peaks only in specs {sorted(spec_peaks[fov] - mask_peaks[fov])}, "
                f"only in channel_masks {sorted(mask_peaks[fov] - spec_peaks[fov])}"
            )
    assert not problems, (
        "specs.yaml and channel_masks.yaml disagree:\n  " + "\n  ".join(problems)
    )
