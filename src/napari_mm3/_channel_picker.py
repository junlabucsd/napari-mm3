import json
import pathlib
import pickle
import re
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import napari
import numpy as np
import tifffile as tiff
import yaml
from napari import Viewer, layers
from skimage.feature import match_template

from ._deriving_widgets import (
    FOVChooserSingle,
    InteractiveSpinBox,
    MM3Container2,
    PlanePicker,
    get_valid_fovs_folder,
    get_valid_planes,
    information,
    load_tiff,
    warning,
)

TIFF_FORMAT_PEAK = "%s_xy%03d_p%04d_%s.tif"
TIFF_FORMAT_NO_PEAK = "%s_xy%03d_%s.tif"
TIFF_FORMAT_PEAK_NO_SUFFIX = "%s_xy%03d_p%04d.tif"

TRANSLUCENT_RED = np.array([1.0, 0.0, 0.0, 0.25])
TRANSLUCENT_GREEN = np.array([0.0, 1.0, 0.0, 0.25])
TRANSLUCENT_BLUE = np.array([0.0, 0.0, 1.0, 0.25])
TRANSPARENT = np.array([0, 0, 0, 0])

SPEC_TO_COLOR = {
    -1: TRANSLUCENT_RED,
    0: TRANSLUCENT_BLUE,
    1: TRANSLUCENT_GREEN,
}

OVERLAY_TEXT = (
    "Interactive channel picker. Click to change channel designation. Double click to do alternate channel designation change."
    "Color code:\n"
    "    Green: A channel with bacteria, \n"
    "    Blue: An empty channel without bacteria, to be used as a template. \n"
    "    Red: A channel to ignore. \n"
    "The number above the channel is the cross-correlation. \n"
    "A higher value means that that the channel is more likely to be empty.\n"
    "'Shapes' layer must be selected to change channel assignment."
)


# function for loading the channel masks
def load_channel_masks(analysis_directory: pathlib.Path) -> dict:
    """Load channel masks dictionary. Should be .yaml but try pickle too."""
    information("Loading channel masks dictionary.")

    # try loading from .yaml before .pkl
    try:
        information("Path:", analysis_directory / "channel_masks.yaml")
        with open(analysis_directory / "channel_masks.yaml", "r") as cmask_file:
            channel_masks = yaml.safe_load(cmask_file)
    except FileNotFoundError:
        warning("Could not load channel masks dictionary from .yaml.")

        try:
            information("Path:", analysis_directory / "channel_masks.pkl")
            with open(analysis_directory / "channel_masks.pkl", "rb") as cmask_file:
                channel_masks = pickle.load(cmask_file)
        except ValueError:
            warning("Could not load channel masks dictionary from .pkl.")

    return channel_masks


def load_specs(analysis_directory: pathlib.Path) -> dict:
    """Load specs dictionary. Should be .yaml but try pickle too."""
    with (analysis_directory / "specs.yaml").open("r") as specs_file:
        specs = yaml.safe_load(specs_file)
    if specs is None:
        file_location = analysis_directory / "specs.yaml"
        raise FileNotFoundError(
            f"Specs file not found. Looked for it in the following location:\n {file_location.absolute().as_posix()}"
        )
    return specs


def save_specs(analysis_folder: pathlib.Path, specs: dict):
    """Save specs dictionary to .yaml file."""
    with (analysis_folder / "specs.yaml").open("w") as specs_file:
        yaml.dump(data=specs, stream=specs_file, default_flow_style=False, tags=None)
    information("Saved channel classifications to specs file")


def load_fov(image_directory: pathlib.Path, fov_id: int) -> np.ndarray:
    """Load image stack for a given FOV.

    Parameters
    ----------
    image_directory : pathlib.Path
        Path to the directory containing the images.
    fov_id : int
        The FOV to load.

    Returns
    -------
    image_fov_stack : np.ndarray
        The image stack for the given FOV.
    """
    information("getting files")
    found_files = list(image_directory.glob("*.tif"))
    print(found_files)
    # need to suport arbitrary length fov spec!
    fov_re = re.compile(r"xy(\d+).tif", re.IGNORECASE)
    matching_files = []
    for f in found_files:
        if int(fov_re.search(f.name).group(1)) == fov_id:
            matching_files.append(f.name)
    information("sorting files")
    matching_files = sorted(matching_files)  # should sort by timepoint
    print(fov_id, image_directory)

    if len(matching_files) == 0:
        information("No data found for FOV " + str(fov_id))
        file_string = re.compile(f"xy{fov_id:02d}.*.tif", re.IGNORECASE)
        print(file_string)
        print([f.name for f in found_files])
        matching_files = [
            f.name for f in found_files if re.search(file_string, f.name)
        ]  # remove pre-path
        print(matching_files)
        information("sorting files")
        matching_files = sorted(matching_files)  # should sort by timepoint

        if len(matching_files) == 0:
            information("No data found for FOV " + str(fov_id))
            return

    image_fov_stack = []

    information("Loading files")
    for img_filename in matching_files:
        with tiff.TiffFile(image_directory / img_filename) as tif:
            image_fov_stack.append(tif.asarray())

    information("numpying files")
    return np.array(image_fov_stack)


'''
def channel_xcorr(img_path: Path, pad_size) -> list:
    """
    Function calculates the cross correlation of images in a
    stack to the first image in the stack.
    The very first value should be all 1s.


    Returns
    -------
    xcorr_array: list
        array of cross correlations over time
    """

    number_of_images = 20
    # switch postfix to c1/c2/c3 auto??
    image_data = load_tiff(img_path)

    if image_data.shape[0] > number_of_images:
        spacing = int(image_data.shape[0] / number_of_images)
        image_data = image_data[::spacing, :, :]
        if image_data.shape[0] > number_of_images:
            image_data = image_data[:number_of_images, :, :]

    first_img = np.pad(image_data[0, :, :], pad_size, mode="reflect")

    xcorr_array = []
    for img in image_data:
        xcorr_array.append(np.max(match_template(first_img, img)))

    return xcorr_array

def compute_xcorr(
    analysis_dir: Path,
    experiment_name: str,
    phase_plane: str,
    channel_masks: dict,  # Trap locations relative to FOV
    user_spec_fovs: list,  # user specified fovs
    num_analyzers: int,
    alignment_pad: int,
) -> dict:
    """
    Compute time autocorrelation for each channel
    """

    crosscorrs = {}

    for fov_id in user_spec_fovs:
        crosscorrs[fov_id] = {}
        pool = Pool(num_analyzers)

        for peak_id in sorted(channel_masks[fov_id].keys()):
            print(
                f"Calculating cross correlations for fov {fov_id + 1} and peak {peak_id}",
                end="\r",
            )
            # currently broken:
            # channel_xcorr(ana_dir, experiment_name, fov_id: int, peak_id: int, phase_plane, pad_size) -> list:
            img_filename = TIFF_FORMAT_PEAK % (
                experiment_name,
                fov_id,
                peak_id,
                phase_plane,
            )
            img_path = analysis_dir / "channels" / img_filename
            crosscorrs[fov_id][peak_id] = pool.apply_async(
                channel_xcorr, args=(img_path, alignment_pad)
            )

        information("Waiting for cross correlation pool to finish for FOV %d." % fov_id)

        pool.close()  # tells the process nothing more will be added.
        pool.join()  # blocks script until everything has been processed and workers exit

        information("Finished cross correlations for FOV %d." % fov_id)

    for fov_id, peaks in crosscorrs.items():
        for peak_id, result in peaks.items():
            if result.successful():
                crosscorrs[fov_id][peak_id] = {
                    "ccs": result.get(),
                    "cc_avg": np.average(result.get()),
                }

            else:
                crosscorrs[fov_id][peak_id] = False

    #    pickle.dump(crosscorrs, xcorrs_file, protocol=pickle.HIGHEST_PROTOCOL)
    json_crosscorrs = {}
    for fov, fov_val in crosscorrs.items():
        json_crosscorrs[str(fov)] = {}
        for peak, peak_val in fov_val.items():
            json_crosscorrs[str(fov)][str(peak)] = {}
            json_crosscorrs[str(fov)][str(peak)]["cc_avg"] = float(peak_val["cc_avg"])
            json_crosscorrs[str(fov)][str(peak)]["ccs"] = list(
                map(float, peak_val["ccs"])
            )

    with open(analysis_dir / "crosscorrs.json", "w") as xcorrs_file:
        json.dump(json_crosscorrs, xcorrs_file, indent=4)

    with open(analysis_dir / "crosscorrs.pkl", "wb") as xcorrs_file:
        pickle.dump(crosscorrs, xcorrs_file, protocol=pickle.HIGHEST_PROTOCOL)

    return crosscorrs
'''


def load_crosscorrs(
    analysis_directory: pathlib.Path, fov_id: int | None = None
) -> dict:
    """Load crosscorrelations dictionary. Should be .yaml but try pickle too.
    Parameters
    ----------
    analysis_directory : pathlib.Path
        Path to the directory containing the analysis files.
    fov_id : int, optional
        The FOV to load. If None, return the entire dictionary.

    Returns
    -------
    cross_corrs : dict
        The crosscorrelations dictionary.
    """
    information("Getting crosscorrs")
    crosscorrs_path = analysis_directory / "crosscorrs.json"
    if not crosscorrs_path.exists():
        raise FileNotFoundError(
            f"crosscorrs.json not found in {analysis_directory}; it is produced by crop traps (CropTraps)."
        )
    with crosscorrs_path.open() as data:
        cross_corrs_str = json.load(data)
        cross_corrs = {}
        for fov in cross_corrs_str:
            cross_corrs[int(fov)] = {}
            for peak in cross_corrs_str[fov]:
                cross_corrs[int(fov)][int(peak)] = cross_corrs_str[fov][peak]
        if fov_id is None:
            return cross_corrs

    fov_crosscorrs = cross_corrs[fov_id]
    average_crosscorrs = {
        peak: fov_crosscorrs[peak]["cc_avg"] for peak in fov_crosscorrs
    }
    return average_crosscorrs


def display_image_stack(viewer: Viewer, image_fov_stack, plane):
    """Display an image stack in napari."""
    images = viewer.add_image(
        np.array(image_fov_stack),
        name="images",
        gamma=0.5,
        contrast_limits=[0, np.percentile(np.array(image_fov_stack), 99.9)],
    )
    viewer.dims.current_step = (0, plane, 0, 0)


def threshold_fov(
    fov: int,
    threshold: float,
    specs: dict,
    crosscorrs: dict,
    channel_masks: dict,
) -> dict:
    """Threshold a FOV based on crosscorrelations.
    Returns
    -------
    specs : dict
        The updated specs dictionary.
    """
    if crosscorrs:
        # update dictionary on initial guess from cross correlations
        peaks = crosscorrs[fov]
        specs[fov] = {}
        for peak_id, xcorrs in peaks.items():
            # default to don't analyze
            specs[fov][peak_id] = -1
            if xcorrs["cc_avg"] < threshold:
                specs[fov][peak_id] = 1
    else:
        # We don't have crosscorrelations for this FOV -- default to ignoring peaks
        specs[fov] = {}
        channel_masks = channel_masks
        for peaks in channel_masks[fov]:
            specs[fov] = {peak_id: -1 for peak_id in peaks.keys()}

    return specs


def display_rectangles(
    viewer: napari.Viewer,
    coords: list,
    sorted_peaks: list,
    peak_annotations: list,
    crosscorrs: dict,
) -> layers.Shapes:
    print("woah")
    assert (
        len(coords) == len(peak_annotations) == len(crosscorrs)
    ), "There are a different number of masks and peaks! Try either deleting specs.yaml, or re-running compile."
    # Set up crosscorrelation text
    properties = {"peaks": sorted_peaks, "crosscorrs": crosscorrs.values()}
    text_parameters = {
        "text": "{crosscorrs:.03f}",
        "size": 8,
        "anchor": "upper_left",
        "visible": True,
        "color": "white",
    }
    print(f"len: {len(peak_annotations)}")

    curr_colors = [SPEC_TO_COLOR[n] for n in peak_annotations]
    print("displaying rectangles ")
    # Add channel boxes.
    shapes_layer = viewer.add_shapes(
        coords,
        face_color=curr_colors,
        properties=properties,
        text=text_parameters,
    )

    return shapes_layer


def regenerate_fov_specs(
    analysis_folder: pathlib.Path,
    fov: int,
    threshold: float,
    overwrite: bool = False,  # whether to start anew or overwrite existing specs.
) -> dict:
    """Regenerate the specs dictionary for a FOV.

    Returns
    -------
    specs : dict
        The updated specs dictionary."""
    try:
        specs = load_specs(analysis_folder)
    except FileNotFoundError:
        specs = {}

    if not overwrite and (fov in specs):
        return specs

    try:
        crosscorrs = load_crosscorrs(analysis_folder)
    except FileNotFoundError:
        crosscorrs = {}

    try:
        channel_masks = load_channel_masks(analysis_directory=analysis_folder)
    except FileNotFoundError:
        channel_masks = None

    new_specs = threshold_fov(fov, threshold, specs, crosscorrs, channel_masks)
    save_specs(analysis_folder=analysis_folder, specs=new_specs)
    return new_specs


@dataclass
class InPaths:
    ana_dir: Path = Path("./analysis")
    tiff_dir: Path = Path("./TIFF")


class ChannelPicker(MM3Container2):
    def __init__(self, viewer: Viewer):
        super().__init__(viewer)
        self.viewer = viewer

        self.in_paths = InPaths()
        self.add_in_folders()

        # Set up viewer
        self.viewer.grid.enabled = False
        self.viewer.text_overlay.text = OVERLAY_TEXT
        self.viewer.text_overlay.visible = True
        self.viewer.text_overlay.color = "white"
        self.valid_fovs = get_valid_fovs_folder(self.in_paths.ana_dir / "channels")
        self.valid_planes = get_valid_planes(self.in_paths.ana_dir / "channels")
        self.fov_picker_widget = FOVChooserSingle(self.valid_fovs)
        self.fov_picker_widget.connect(self.update_fov)
        self.append(self.fov_picker_widget)

        self.threshold_widget = InteractiveSpinBox(
            label="crosscorrelation threshold",
            tooltip="the autocorrelation threshold for discerning whether or not a given channel is empty.",
            min=0,
            max=1.006,
            value=0.97,
            step=0.005,
            use_float=True,
        )
        self.threshold_widget.connect(self.update_threshold)
        self.append(self.threshold_widget)

        self.threshold = self.threshold_widget.value
        self.plane_widget = PlanePicker(
            self.valid_planes,
            label="Default plane",
            tooltip="Imaging plane to display by default",
        )
        self.plane_widget.changed.connect(self.set_plane)
        self.append(self.plane_widget)
        self.set_plane()

        try:
            self.update_fov()
        except:  # noqa: E722
            Warning("Failed to load FOV")

        # v = napari.current_viewer()
        # if isinstance(v, Viewer):
        #     v.layers["coords"].bind_key(
        #         "a", lambda _: self.fov_picker_widget._increment(), overwrite=True
        #     )

    def update_fov(self):
        self.cur_fov = self.fov_picker_widget.value
        self.specs = regenerate_fov_specs(
            self.in_paths.ana_dir, self.cur_fov, self.threshold, overwrite=False
        )
        image_fov_stack = load_fov(self.in_paths.tiff_dir, self.cur_fov)
        self.sorted_peaks = list(sorted(self.specs[self.cur_fov].keys()))
        self.sorted_specs = [self.specs[self.cur_fov][p] for p in self.sorted_peaks]

        self.viewer.layers.clear()
        display_image_stack(self.viewer, image_fov_stack, self.default_plane)

        self.crosscorrs = load_crosscorrs(self.in_paths.ana_dir, self.cur_fov)
        self.channel_masks = load_channel_masks(self.in_paths.ana_dir)[self.cur_fov]
        self.coords = []
        for peak, bbox in self.channel_masks.items():
            min_row, max_row = bbox[0]
            min_col, max_col = bbox[1]
            rect = np.array(
                [
                    [min_row, min_col],
                    [min_row, max_col],
                    [max_row, max_col],
                    [max_row, min_col],
                ]
            )
            self.coords.append(rect)
        print(self.coords)
        shapes_layer = display_rectangles(
            self.viewer,
            self.coords,
            self.sorted_peaks,
            self.sorted_specs,
            self.crosscorrs,
        )

        shapes_layer.mouse_drag_callbacks.append(self.update_classification)
        shapes_layer.mouse_drag_callbacks.append(self.draw_shapes)

    def update_classification(self, shapes_layer: layers.Shapes, event):
        shape_idx, _ = shapes_layer.get_value(event.position, world=True)
        # Figure out what is under our cursors. If nothing, kick out.
        if shape_idx is None:
            return

        # Would be nice to do this with modulo, but sadly we chose -1 0 1 as our convention instead of 0 1 2
        next_color = {-1: 0, 0: 1, 1: -1}
        self.sorted_specs[shape_idx] = (
            next_color[self.sorted_specs[shape_idx]]
            if event.button == 1
            else next_color[next_color[self.sorted_specs[shape_idx]]]
        )
        self.specs[self.cur_fov][self.sorted_peaks[shape_idx]] = self.sorted_specs[
            shape_idx
        ]
        save_specs(self.in_paths.ana_dir, self.specs)

    def draw_shapes(self, shapes_layer, event):
        # Redraw extant rectangles
        curr_colors = [SPEC_TO_COLOR[n] for n in self.sorted_specs]

        if len(self.viewer.layers) > 1 and (self.viewer.layers[1] is not None):
            try:
                shapes_layer.data = []
            except IndexError as e:
                print(f"wtf ! {self.viewer.layers}")
                print(len(self.viewer.layers))
                return
        # redraw with updated colors
        shapes_layer.add(self.coords, shape_type="rectangle", face_color=curr_colors)

    def update_threshold(self, shapes_layer):
        self.threshold = self.threshold_widget.value
        self.specs = regenerate_fov_specs(
            self.in_paths.ana_dir, self.cur_fov, self.threshold, overwrite=True
        )
        self.sorted_peaks = list(sorted(self.specs[self.cur_fov].keys()))
        self.sorted_specs = [self.specs[self.cur_fov][p] for p in self.sorted_peaks]
        self.viewer.layers.pop()
        shapes_layer = display_rectangles(
            self.viewer,
            self.coords,
            self.sorted_peaks,
            self.sorted_specs,
            self.crosscorrs,
        )
        shapes_layer.mouse_drag_callbacks.append(self.update_classification)
        shapes_layer.mouse_drag_callbacks.append(self.draw_shapes)

    def next_fov(self):
        pass

    def set_plane(self):
        self.default_plane = int(self.plane_widget.value[-1]) - 1
        self.viewer.dims.current_step = (0, self.default_plane, 0, 0)
        try:
            self.viewer.layers[0].reset_contrast_limits()
            self.viewer.layers[0].gamma = 0.5
        except IndexError:
            pass
