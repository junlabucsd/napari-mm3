"""Segment mother-machine traps with the fine-tuned Omnipose model.

Needs the omnipose extra: `pip install napari-mm3[omnipose]`.
Reads: raw phase stacks in analysis/channels (not the background-subtracted ones).
Writes: one (T, Y, X) uint16 label stack per trap.
Output names: analysis/segmented/<exp>_xyFFF_pPPPP_seg_omnipose.tif
"""

import argparse
import importlib.util
import logging
import multiprocessing
import platform
from dataclasses import dataclass
from enum import StrEnum
from multiprocessing.pool import Pool
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import numpy as np
import tifffile as tiff
from magicgui.widgets import Container, PushButton
from napari import Viewer
from napari.qt.threading import thread_worker
from napari.utils import progress

from ._deriving_widgets import (
    FOVList,
    MM3Container2,
    get_valid_fovs_folder,
    get_valid_planes,
    information,
    load_specs,
    load_tiff,
)
from .utils import TIFF_FORMAT_PEAK, TYXImage, TYXLabels

# torch and omnipose are imported only inside the pool workers, never in the calling
# process (napari), so their thread settings and logging changes stay out of it.
if TYPE_CHECKING:
    from cellpose_omni.models import CellposeModel

# Tiles per network pass. Large batches are what make a GPU worthwhile, since a single
# trap frame is too small to keep it busy; on a CPU they are slower.
TILES_PER_BATCH_CPU = 2
TILES_PER_BATCH_GPU = 128


class TorchBackend(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"  # needs macOS 14+; torch's MPS backend crashes on older versions


# Apple silicon Macs default to the GPU. 8 workers keep it busy; with 20 it was slower.
if platform.system() == "Darwin" and platform.machine() == "arm64":
    DEFAULT_BACKEND = TorchBackend.MPS
    DEFAULT_NUM_WORKERS = 8
else:
    DEFAULT_BACKEND = TorchBackend.CPU
    DEFAULT_NUM_WORKERS = multiprocessing.cpu_count()


@dataclass
class InPaths:
    model_file: Path = (
        Path(__file__).parent
        / "bact_phase_omni_mother_machine_100ep_wholeblur_aspartate15ep"
    )
    channel_folder: Annotated[Path, {"mode": "d"}] = Path("./analysis/channels")
    specs_path: Path = Path("./analysis/specs.yaml")
    experiment_name: str = ""


@dataclass
class OutPaths:
    segment_folder: Annotated[Path, {"mode": "d"}] = Path("./analysis/segmented")
    cell_data_folder: Annotated[Path, {"mode": "d"}] = Path("./analysis/cell_data")


@dataclass
class RunParams:
    FOVs: FOVList
    phase_plane: str
    # -1.0 widens the outlines towards the hand-made cell area without fusing
    # neighbours; 0.4 is Omnipose's default flow threshold. The ranges are those of
    # Omnipose's own GUI.
    mask_threshold: Annotated[float, {"min": -6.0, "max": 6.0, "step": 0.1}] = -1.0
    flow_threshold: Annotated[float, {"min": 0.0, "max": 1.0, "step": 0.1}] = 0.4
    num_analyzers: Annotated[
        int,
        {
            "tooltip": "Number of worker processes: traps segmented in parallel for "
            "a run, frame chunks for a preview.",
            "min": 1,
        },
    ] = DEFAULT_NUM_WORKERS
    backend: TorchBackend = DEFAULT_BACKEND


def gen_default_run_params(in_paths: InPaths) -> RunParams:
    all_fovs = get_valid_fovs_folder(in_paths.channel_folder)
    planes = get_valid_planes(in_paths.channel_folder)
    params = RunParams(FOVs=FOVList(all_fovs), phase_plane=planes[0])
    params.__annotations__["phase_plane"] = Annotated[str, {"choices": planes}]
    return params


def load_omnipose_model(model_file: Path, backend: TorchBackend) -> "CellposeModel":
    """Load the Omnipose model onto the torch `backend`.

    The number of input channels and output classes are read from the saved weights.
    Raises ImportError if the omnipose extra is not installed.
    """
    try:
        import torch
        from cellpose_omni import models
    except ImportError as err:
        raise ImportError(
            f"omnipose failed to import ({err}). "
            "It is an optional dependency: pip install 'napari-mm3[omnipose]'"
        ) from err

    # Importing omnipose sets the root logger to INFO, and it then logs every tiled or
    # blank frame, which floods the console.
    logging.getLogger().setLevel(logging.WARNING)

    if not model_file.exists():
        raise FileNotFoundError(f"Omnipose model not found: {model_file}")

    # Read the network shape from the weights: the first conv's input channels, and
    # the last conv's output channels. A 2D Omnipose model has one more output channel
    # than classes, since the two flow components count as one class.
    state = torch.load(model_file, map_location="cpu")
    nchan = state["downsample.down.res_down_0.conv.conv_0.2.weight"].shape[1]
    nclasses = state["output.2.weight"].shape[0] - 1
    return models.CellposeModel(
        pretrained_model=str(model_file),
        device=torch.device(backend),
        omni=True,
        nchan=nchan,
        nclasses=nclasses,
    )


def run_network(model: "CellposeModel", phase_stack: TYXImage) -> np.ndarray:
    """Run the neural network on a whole trap: the first half of segmentation.

    Takes a (T, Y, X) phase stack and returns (T, 4, Y, X) per-pixel maps: flow y and
    flow x (pointing towards the cell's middle), distance to the cell edge, and boundary.
    `segment_stack` then turns these maps into cell labels.

    Duplicates padding/tiling/blending from Omnipose's `CellposeModel.eval`, because neither
    way of giving it a stack is usable for us.

    - A list or array of frames goes through the network one frame at a time, which
      leaves a GPU mostly idle.
    - An `omnipose.data.eval_set` is batched, but a batch with no cells discards the
      masks of every frame before it. It also takes the number of flow steps from the
      first batch's average instead of from each frame, which changes the outlines.

    If a later version fixes the batched mode, this function can probably go.
    (as of omnipose 1.0.7.dev75, commit 492ca01):
    """
    from cellpose_omni import transforms

    # All frames have the same shape, so they share one tile layout and one crop.
    frame_tiles = []
    for frame in phase_stack:
        image = transforms.convert_image(
            frame, channels=[0, 0], normalize=False, nchan=model.nchan, omni=True
        )
        image = transforms.normalize_img(image, omni=True)
        padded, (rows, cols) = transforms.pad_image_ND(image.transpose(2, 0, 1))
        tiles, tile_slices, padded_shape, _ = transforms.make_tiles_ND(padded)
        frame_tiles.append(tiles)
    all_tiles = np.concatenate(frame_tiles)

    on_cpu = model.device.type == "cpu"
    batch_size = TILES_PER_BATCH_CPU if on_cpu else TILES_PER_BATCH_GPU
    tile_fields = np.concatenate(
        [
            model.network(all_tiles[start : start + batch_size])[0]
            for start in range(0, len(all_tiles), batch_size)
        ]
    )

    # Blend each frame's overlapping tiles, then crop off the padding.
    fields = [
        transforms.average_tiles_ND(one_frame, tile_slices, padded_shape)
        for one_frame in np.split(tile_fields, len(phase_stack))
    ]
    return np.stack(fields)[:, :, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def segment_stack(
    model: "CellposeModel",
    phase_stack: TYXImage,
    mask_threshold: float,
    flow_threshold: float,
) -> TYXLabels:
    """Segment a (T, Y, X) phase stack; return (T, Y, X) uint16 labels."""
    import omnipose.core
    import torch

    label_images = []
    for flow_y, flow_x, distance, boundary in run_network(model, phase_stack):
        label_image, *_ = omnipose.core.compute_masks(
            np.stack([flow_y, flow_x]),
            distance,
            bd=boundary,
            mask_threshold=mask_threshold,
            flow_threshold=flow_threshold,
            # Clustering merges the over-split cells that the default recovery gives.
            cluster=True,
            min_size=15,
            nclasses=model.nclasses,
            # Always on the CPU: for images this small, the flow-error check is about
            # 40 times slower on MPS.
            use_gpu=False,
            device=torch.device("cpu"),
        )
        label_images.append(label_image)

    label_stack = np.stack(label_images)
    assert label_stack.shape == phase_stack.shape, (
        label_stack.shape,
        phase_stack.shape,
    )
    max_label = label_stack.max()
    assert (
        max_label < np.iinfo(np.uint16).max
    ), f"label {max_label} doesn't fit in uint16"
    return label_stack.astype(np.uint16)


# Set in each worker by `_init_worker`; None in the main process. Exactly one of the
# two is set in a worker: the model, or the error that stopped it loading. The error
# is kept so that `segment_in_worker` can raise it in the caller: a worker that died
# at startup would just be restarted by the Pool, forever.
_worker_model: "CellposeModel | None" = None
_worker_load_error: Exception | None = None


def _init_worker(model_file: Path, backend: TorchBackend) -> None:
    """Pool initializer: load the model in this worker and make it single-threaded."""
    global _worker_model, _worker_load_error
    # Workaround: numcodecs creates a lock when imported. Under spawn that lock is a
    # named semaphore, and a worker that later crashes (seen on macOS 13) leaves it
    # behind, so a "leaked semaphore" warning appears at exit. Under fork the lock is
    # unlinked at once.
    multiprocessing.set_start_method("fork", force=True)
    try:
        import numcodecs.blosc  # noqa: F401
    finally:
        multiprocessing.set_start_method("spawn", force=True)

    import torch
    from threadpoolctl import threadpool_limits

    try:
        _worker_model = load_omnipose_model(model_file, backend)
    except Exception as err:
        _worker_load_error = RuntimeError(
            f"Could not load the Omnipose model on backend '{backend}': {err}. "
            "If the backend is unavailable on this machine, pick another one; when "
            "replaying a saved history, edit the backend in history.json."
        )
    # Set after loading, since importing omnipose changes the thread settings. Whole
    # traps run in parallel, so each worker must stay on one core.
    torch.set_num_threads(1)
    threadpool_limits(1)


def segment_in_worker(task: tuple[TYXImage, float, float]) -> TYXLabels:
    """Pool task: segment a phase stack with this worker's model.

    `task` is (phase stack, mask threshold, flow threshold). The stack is passed in and
    the labels returned, so all file reading and writing stays in the calling process.
    Use it with a pool from `start_omnipose_workers`.
    """
    if _worker_load_error is not None:
        raise _worker_load_error
    import joblib

    phase_stack, mask_threshold, flow_threshold = task
    # Omnipose's clustering (DBSCAN, n_jobs=-1) starts a thread per core to query
    # neighbours; the sequential backend overrides that and runs it in this thread.
    with joblib.parallel_config(backend="sequential"):
        return segment_stack(_worker_model, phase_stack, mask_threshold, flow_threshold)


def start_omnipose_workers(
    model_file: Path, backend: TorchBackend, num_workers: int
) -> Pool:
    """Start `num_workers` single-threaded worker processes, each with its own model.

    Returns at once; the workers load the model in the background, so the first task
    waits for that. Shut the pool down with `close()` then `join()`: a bare `with`
    block terminates the workers, which leaks semaphores. Raises ImportError if the
    omnipose extra is missing.
    """
    if importlib.util.find_spec("cellpose_omni") is None:
        raise ImportError(
            "omnipose is not installed. "
            "It is an optional dependency: pip install 'napari-mm3[omnipose]'"
        )
    if not model_file.exists():
        raise FileNotFoundError(f"Omnipose model not found: {model_file}")
    # spawn, not fork: forking a process that has used torch is unsafe.
    context = multiprocessing.get_context("spawn")
    return context.Pool(
        num_workers, initializer=_init_worker, initargs=(model_file, backend)
    )


def preview_segment(
    worker_pool: Pool,
    num_workers: int,
    in_paths: InPaths,
    run_params: RunParams,
    fov_id: int,
    peak_id: int,
) -> TYXLabels:
    """Segment one trap and return its labels without writing anything.

    Blocks until done. `worker_pool` is a pool of `num_workers` workers from
    `start_omnipose_workers`; keep it open between previews so the model loads only
    once. The trap's frames are split into chunks across the workers. The thresholds are
    read from `run_params` on every call, so changing them needs no restart; changing
    the model file, backend or worker count does.
    """
    phase_name = TIFF_FORMAT_PEAK % (
        in_paths.experiment_name,
        fov_id,
        peak_id,
        run_params.phase_plane,
    )
    phase_stack = load_tiff(in_paths.channel_folder / phase_name)
    # Frames are segmented independently, so chunks need no label renumbering. With
    # fewer frames than workers, array_split yields empty chunks, which are dropped.
    chunks = [chunk for chunk in np.array_split(phase_stack, num_workers) if len(chunk)]
    tasks = [
        (chunk, run_params.mask_threshold, run_params.flow_threshold)
        for chunk in chunks
    ]
    return np.concatenate(worker_pool.map(segment_in_worker, tasks))


def segment_omnipose(
    in_paths: InPaths,
    run_params: RunParams,
    out_paths: OutPaths,
) -> None:
    """Segment every trap with spec == 1 in the chosen FOVs and save its label stack.

    Traps run in `run_params.num_analyzers` worker processes.
    """
    out_paths.segment_folder.mkdir(exist_ok=True)
    out_paths.cell_data_folder.mkdir(exist_ok=True)

    specs = load_specs(in_paths.specs_path)
    fov_ids = sorted(fov for fov in specs if fov in run_params.FOVs)

    phase_paths = []
    seg_paths = []
    for fov_id in fov_ids:
        # spec 1 means analyze; 0 is an empty trap and -1 is ignored.
        peak_ids = sorted(peak for peak, spec in specs[fov_id].items() if spec == 1)
        for peak_id in peak_ids:
            phase_name = TIFF_FORMAT_PEAK % (
                in_paths.experiment_name,
                fov_id,
                peak_id,
                run_params.phase_plane,
            )
            seg_name = TIFF_FORMAT_PEAK % (
                in_paths.experiment_name,
                fov_id,
                peak_id,
                "seg_omnipose",
            )
            phase_paths.append(in_paths.channel_folder / phase_name)
            seg_paths.append(out_paths.segment_folder / seg_name)

    # imap reads every trap stack up front; they are small, so this costs little memory.
    tasks = (
        (load_tiff(phase_path), run_params.mask_threshold, run_params.flow_threshold)
        for phase_path in phase_paths
    )
    information(
        f"Segmenting {len(seg_paths)} traps with {run_params.num_analyzers} workers."
    )
    # The first trap finishes only after every worker has loaded the model.
    information(f"Loading the Omnipose model in {run_params.num_analyzers} workers...")
    with start_omnipose_workers(
        in_paths.model_file, run_params.backend, run_params.num_analyzers
    ) as pool:
        starting_pids = {worker.pid for worker in pool._pool}
        label_stacks = pool.imap(segment_in_worker, tasks)
        for seg_path, label_stack in progress(
            zip(seg_paths, label_stacks), total=len(seg_paths), desc="Segmenting traps"
        ):
            tiff.imwrite(seg_path, label_stack, compression="zlib")
        # Let the workers exit normally; terminating them leaks semaphores.
        pool.close()
        pool.join()
        # Workaround: Pool has no public way to see replaced workers, so read the
        # private `_pool`. Workers that crash while loading (seen on macOS 13) are
        # replaced by the Pool and do not affect results.
        num_replaced = len(starting_pids - {worker.pid for worker in pool._pool})

    if num_replaced:
        information(
            f"{num_replaced} worker process(es) crashed and were replaced; "
            "results are unaffected."
        )
    information("Finished segmentation.")


class SegmentOmnipose(MM3Container2):
    """Run Omnipose on all traps, or preview it on one trap at a time.

    Navigating shows a trap's raw phase stack without segmenting it. "generate preview"
    segments the shown trap in a persistent one-worker pool, which loads the model on
    the first preview and is reused until the model file or backend changes.
    """

    def __init__(self, viewer: Viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.in_paths = InPaths()
        self.preview_pool: Pool | None = None
        # The (model_file, backend, num_workers) the preview pool was started with.
        self.preview_pool_key: tuple[Path, TorchBackend, int] | None = None
        try:
            self.run_params = gen_default_run_params(self.in_paths)
            self.out_paths = OutPaths()
            self.initialized = True
        except (FileNotFoundError, ValueError):
            self.initialized = False
        self.regen_widgets()

    def regen_widgets(self) -> None:
        super().regen_widgets()
        if not self.initialized:
            return
        self.cur_fov_idx = 0
        self.cur_peak_idx = 0

        self.decrement_fov_widget = PushButton(text="prev fov")
        self.increment_fov_widget = PushButton(text="next fov")
        self.decrement_fov_widget.clicked.connect(self.decrement_fov)
        self.increment_fov_widget.clicked.connect(self.increment_fov)
        self.append(
            Container(
                widgets=[self.decrement_fov_widget, self.increment_fov_widget],
                layout="horizontal",
            )
        )

        self.decrement_peak_widget = PushButton(text="prev peak")
        self.increment_peak_widget = PushButton(text="next peak")
        self.decrement_peak_widget.clicked.connect(self.decrement_peak)
        self.increment_peak_widget.clicked.connect(self.increment_peak)
        self.append(
            Container(
                widgets=[self.decrement_peak_widget, self.increment_peak_widget],
                layout="horizontal",
            )
        )

        self.preview_widget = PushButton(label="generate preview")
        self.preview_widget.clicked.connect(self.generate_preview)
        self.append(self.preview_widget)
        self.show_phase()

    def run(self) -> None:
        # Free the preview workers' cores and memory for the run's own pool.
        self.close_preview_pool()
        segment_omnipose(self.in_paths, self.run_params, self.out_paths)

    def close_preview_pool(self) -> None:
        """Shut down the preview pool, if any; blocks until its workers exit."""
        if self.preview_pool is not None:
            self.preview_pool.close()
            self.preview_pool.join()
        self.preview_pool = None
        self.preview_pool_key = None

    def current_trap(self) -> tuple[int, int]:
        """Return (fov_id, peak_id) of the trap being shown."""
        fov_id = self.run_params.FOVs[self.cur_fov_idx]
        return fov_id, self.peak_ids(fov_id)[self.cur_peak_idx]

    def peak_ids(self, fov_id: int) -> list[int]:
        """Return the sorted ids of the traps to analyze (spec 1) in an FOV."""
        specs = load_specs(self.in_paths.specs_path)
        return sorted(peak for peak, spec in specs[fov_id].items() if spec == 1)

    def increment_fov(self) -> None:
        self.cur_fov_idx = min(self.cur_fov_idx + 1, len(self.run_params.FOVs) - 1)
        self.cur_peak_idx = 0
        self.show_phase()

    def decrement_fov(self) -> None:
        self.cur_fov_idx = max(self.cur_fov_idx - 1, 0)
        self.cur_peak_idx = 0
        self.show_phase()

    def increment_peak(self) -> None:
        fov_id = self.run_params.FOVs[self.cur_fov_idx]
        last_peak_idx = len(self.peak_ids(fov_id)) - 1
        self.cur_peak_idx = min(self.cur_peak_idx + 1, last_peak_idx)
        self.show_phase()

    def decrement_peak(self) -> None:
        self.cur_peak_idx = max(self.cur_peak_idx - 1, 0)
        self.show_phase()

    def show_phase(self) -> None:
        """Replace the viewer's layers with the current trap's raw phase stack."""
        fov_id, peak_id = self.current_trap()
        phase_name = TIFF_FORMAT_PEAK % (
            self.in_paths.experiment_name,
            fov_id,
            peak_id,
            self.run_params.phase_plane,
        )
        self.viewer.layers.clear()
        self.viewer.add_image(
            load_tiff(self.in_paths.channel_folder / phase_name),
            name=f"phase_xy{fov_id:03d}_p{peak_id:04d}",
        )

    def generate_preview(self) -> None:
        """Segment the current trap in the background and add the labels on return."""
        num_workers = self.run_params.num_analyzers
        pool_key = (self.in_paths.model_file, self.run_params.backend, num_workers)
        pool_started = pool_key != self.preview_pool_key
        if pool_started:
            self.close_preview_pool()
            self.preview_pool = start_omnipose_workers(*pool_key)
            self.preview_pool_key = pool_key

        fov_id, peak_id = self.current_trap()
        trap_label = f"xy{fov_id:03d} p{peak_id:04d}"
        pool_note = f" (starting {num_workers} workers first)" if pool_started else ""
        information(f"Segmenting {trap_label} for preview{pool_note}...")
        worker = thread_worker(
            preview_segment, progress={"total": 0, "desc": "Omnipose preview"}
        )(
            self.preview_pool,
            num_workers,
            self.in_paths,
            self.run_params,
            fov_id,
            peak_id,
        )

        def show_labels(labels: TYXLabels) -> None:
            information(f"Preview of {trap_label} done.")
            labels_layer = self.viewer.add_labels(
                labels,
                name=f"seg_omnipose_xy{fov_id:03d}_p{peak_id:04d}",
            )
            # Outlines show segmentation errors more clearly than filled masks.
            labels_layer.contour = 1

        def restore_button() -> None:
            self.preview_widget.enabled = True
            self.preview_widget.text = "generate preview"

        worker.returned.connect(show_labels)
        # A worker that fails also emits finished, so the button comes back on error.
        worker.finished.connect(restore_button)
        self.preview_widget.enabled = False
        self.preview_widget.text = f"segmenting {trap_label}..."
        worker.start()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Segment traps with the fine-tuned Omnipose model"
    )
    parser.add_argument(
        "--model-file",
        type=Path,
        default=InPaths.model_file,
        help="Omnipose model (default: fine-tuned model shipped with the module)",
    )
    parser.add_argument(
        "--channel-folder",
        type=Path,
        default=InPaths.channel_folder,
        help=f"Folder with raw phase stacks (default: {InPaths.channel_folder})",
    )
    parser.add_argument(
        "--specs-path",
        type=Path,
        default=InPaths.specs_path,
        help=f"Path to specs.yaml (default: {InPaths.specs_path})",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=InPaths.experiment_name,
        help="Prefix of the TIFF file names (default: empty)",
    )
    parser.add_argument(
        "--segment-folder",
        type=Path,
        default=OutPaths.segment_folder,
        help=f"Output folder for label stacks (default: {OutPaths.segment_folder})",
    )
    parser.add_argument(
        "--cell-data-folder",
        type=Path,
        default=OutPaths.cell_data_folder,
        help=f"Output folder for cell data (default: {OutPaths.cell_data_folder})",
    )
    parser.add_argument(
        "--fov-list",
        type=str,
        default=None,
        help="FOVs to process, e.g. '1,3,5' or '1-5,10' (default: all FOVs)",
    )
    parser.add_argument(
        "--phase-plane",
        type=str,
        default=None,
        help="Phase plane to segment, e.g. 'c1' (default: first available)",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=RunParams.mask_threshold,
        help=(
            "Omnipose mask threshold; lower gives wider outlines "
            f"(default: {RunParams.mask_threshold})"
        ),
    )
    parser.add_argument(
        "--flow-threshold",
        type=float,
        default=RunParams.flow_threshold,
        help=f"Omnipose flow threshold (default: {RunParams.flow_threshold})",
    )
    parser.add_argument(
        "--backend",
        type=TorchBackend,
        choices=list(TorchBackend),
        default=RunParams.backend,
        help=(
            f"Torch backend (default: {RunParams.backend}). "
            "mps needs macOS 14 or newer."
        ),
    )
    parser.add_argument(
        "--num-analyzers",
        type=int,
        default=RunParams.num_analyzers,
        help=(
            "Number of traps segmented in parallel "
            f"(default: {RunParams.num_analyzers})"
        ),
    )
    args = parser.parse_args()

    in_paths = InPaths(
        model_file=args.model_file,
        channel_folder=args.channel_folder,
        specs_path=args.specs_path,
        experiment_name=args.experiment_name,
    )
    run_params = gen_default_run_params(in_paths)
    if args.fov_list is not None:
        run_params.FOVs = FOVList(args.fov_list)
    if args.phase_plane is not None:
        run_params.phase_plane = args.phase_plane
    run_params.mask_threshold = args.mask_threshold
    run_params.flow_threshold = args.flow_threshold
    run_params.num_analyzers = args.num_analyzers
    run_params.backend = args.backend
    out_paths = OutPaths(
        segment_folder=args.segment_folder, cell_data_folder=args.cell_data_folder
    )
    segment_omnipose(in_paths, run_params, out_paths)
