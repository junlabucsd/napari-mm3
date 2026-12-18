"""Segment mother-machine traps with the fine-tuned Omnipose model.

Reads raw phase stacks from `analysis/channels` (the images the model was trained on,
not the background-subtracted ones) and writes one (T, Y, X) uint16 label stack per
trap to `analysis/segmented/<exp>_xyFFF_pPPPP_seg_omnipose.tif`.

Omnipose is an optional dependency: `pip install napari-mm3[omnipose]`. The settings
below are the ones the model was validated with during training.

Traps are segmented in parallel, one single-threaded worker process per trap at a
time. Omnipose keeps only about two cores busy on a single trap, so many traps at once
use the machine far better than threads inside one trap.

Example usage, from the experiment folder:
    python -m napari_mm3.segment_omnipose --phase-plane c1 --fov-list 1-3
"""

import argparse
import importlib.util
import logging
import multiprocessing
from dataclasses import dataclass
from enum import StrEnum
from multiprocessing.pool import Pool
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import numpy as np
import tifffile as tiff

from ._deriving_widgets import (
    FOVList,
    get_valid_fovs_folder,
    get_valid_planes,
    information,
    load_specs,
    load_tiff,
)
from .utils import TIFF_FORMAT_PEAK, TYXImage, TYXLabels

if TYPE_CHECKING:
    from cellpose_omni.models import CellposeModel

# Omnipose's own diameter-based rescaling is off: the model was trained at the images'
# native pixel size, so diameter 0 leaves them unscaled.
EVAL_DIAMETER_PX = 0
# Clustering merges the over-split cells that Omnipose's default mask recovery gives.
EVAL_CLUSTER = True


class TorchBackend(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"  # needs macOS 14+; torch's MPS backend crashes on older versions


@dataclass
class InPaths:
    model_file: Path = (
        Path(__file__).parent / "bact_phase_omni_mother_machine_100ep_wholeblur"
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
    # neighbours; 0.4 is Omnipose's default flow threshold.
    mask_threshold: float = -1.0
    flow_threshold: float = 0.4
    num_analyzers: Annotated[
        int, {"tooltip": "Number of traps segmented in parallel.", "min": 1}
    ] = multiprocessing.cpu_count()


def gen_default_run_params(in_paths: InPaths) -> RunParams:
    """Default RunParams: every FOV and the first plane in the channels folder."""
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
        from omnipose import utils as omnipose_utils
    except ImportError as err:
        raise ImportError(
            f"omnipose failed to import ({err}). "
            "It is an optional dependency: pip install 'napari-mm3[omnipose]'"
        ) from err

    # Omnipose logs every tiled frame at INFO, which floods the console.
    omnipose_utils.omnipose_logger.setLevel(logging.WARNING)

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


def segment_stack(
    model: "CellposeModel",
    phase_stack: TYXImage,
    mask_threshold: float,
    flow_threshold: float,
    diameter_px: float = EVAL_DIAMETER_PX,
    cluster: bool = EVAL_CLUSTER,
) -> TYXLabels:
    """Segment a (T, Y, X) phase stack; return (T, Y, X) uint16 labels."""
    label_images, _, _ = model.eval(
        list(phase_stack),
        channels=[0, 0],
        diameter=diameter_px,
        omni=True,
        mask_threshold=mask_threshold,
        cluster=cluster,
        flow_threshold=flow_threshold,
        show_progress=False,
    )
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


# Each pool worker holds its own model, loaded once by `_init_worker`. A module global
# is the way to hand state to the functions a Pool runs, which can only take arguments
# that are cheap to pickle per task.
_worker_model: "CellposeModel | None" = None
# Keeps the worker's BLAS/OpenMP thread limit in force for the life of the process.
_worker_thread_limit = None


def _init_worker(model_file: Path, backend: TorchBackend) -> None:
    """Pool initializer: load the model in this worker and make it single-threaded."""
    global _worker_model, _worker_thread_limit
    # numcodecs (imported by omnipose's image readers) creates a lock at import time
    # with the default start method. Under spawn that lock is a named semaphore
    # registered with the resource tracker, and a worker that crashes later in its
    # imports leaves it behind, which prints a "leaked semaphore" warning at exit.
    # A fork-context lock is unlinked as soon as it is created, so import it under
    # fork. Nothing else in the worker starts processes, so the switch is harmless.
    multiprocessing.set_start_method("fork", force=True)
    try:
        import numcodecs.blosc  # noqa: F401
    finally:
        multiprocessing.set_start_method("spawn", force=True)

    import torch
    from threadpoolctl import threadpool_limits

    _worker_model = load_omnipose_model(model_file, backend)
    # Set after loading, since importing omnipose changes the thread settings. Whole
    # traps run in parallel, so each worker must stay on one core.
    torch.set_num_threads(1)
    _worker_thread_limit = threadpool_limits(1)


def segment_in_worker(task: tuple[TYXImage, float, float]) -> TYXLabels:
    """Pool task: segment a phase stack with this worker's model.

    `task` is (phase stack, mask threshold, flow threshold). The stack is passed in and
    the labels returned, so all file reading and writing stays in the calling process.
    Use it with a pool from `start_omnipose_workers`.
    """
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

    Returns at once; the workers spawn, import torch and omnipose and load the model in
    the background, so the first task waits for that (about 6 s for one worker, about
    12 s for 20). Only the workers import torch and omnipose, so the calling process
    (napari) is left untouched. The caller owns the pool and must shut it down: call
    `close()` then `join()` so the workers exit normally (a `with` block alone
    terminates them, which leaks semaphores). Raises ImportError if the omnipose extra
    is not installed.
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


def segment_omnipose(
    in_paths: InPaths,
    run_params: RunParams,
    out_paths: OutPaths,
    backend: TorchBackend = TorchBackend.CPU,
) -> None:
    """Segment every trap with spec == 1 in the chosen FOVs and save its label stack.

    Traps run in `run_params.num_analyzers` worker processes. `backend` is not a
    RunParam so that saved parameter histories replay on any machine. Torch's MPS
    backend crashes before macOS 14, so the default is the CPU.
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

    # imap queues every trap up front. A trap stack is small (about 0.3 MB), so that
    # costs little memory.
    tasks = (
        (load_tiff(phase_path), run_params.mask_threshold, run_params.flow_threshold)
        for phase_path in phase_paths
    )
    information(
        f"Segmenting {len(seg_paths)} traps with {run_params.num_analyzers} workers."
    )
    report_every = max(1, len(seg_paths) // 10)
    with start_omnipose_workers(
        in_paths.model_file, backend, run_params.num_analyzers
    ) as pool:
        starting_pids = {worker.pid for worker in pool._pool}
        label_stacks = pool.imap(segment_in_worker, tasks)
        for n_done, (seg_path, label_stack) in enumerate(
            zip(seg_paths, label_stacks), 1
        ):
            tiff.imwrite(seg_path, label_stack, compression="zlib")
            if n_done % report_every == 0 or n_done == len(seg_paths):
                information(f"Segmented {n_done} of {len(seg_paths)} traps.")
        # Let the workers exit normally; terminating them leaks semaphores.
        pool.close()
        pool.join()
        # About 2% of worker processes crash while loading native libraries (dyld on
        # macOS 13.1). The Pool replaces them, so results are unaffected. Pool has no
        # public way to see replaced workers, hence the private `_pool`.
        num_replaced = len(starting_pids - {worker.pid for worker in pool._pool})

    if num_replaced:
        information(
            f"{num_replaced} worker process(es) crashed and were replaced; "
            "results are unaffected."
        )
    information("Finished segmentation.")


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
        default=TorchBackend.CPU,
        help="Torch backend (default: cpu). mps needs macOS 14 or newer.",
    )
    parser.add_argument(
        "--num-analyzers",
        type=int,
        default=RunParams.num_analyzers,
        help=(
            "Number of traps segmented in parallel "
            f"(default: the number of CPU cores, {RunParams.num_analyzers})"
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
    out_paths = OutPaths(
        segment_folder=args.segment_folder, cell_data_folder=args.cell_data_folder
    )
    segment_omnipose(in_paths, run_params, out_paths, backend=args.backend)
