"""Import every widget listed in napari.yaml. The only test that runs without tests/data (e.g. in CI)."""

import importlib
from pathlib import Path

import pytest
import yaml

import napari_mm3

MANIFEST = yaml.safe_load(
    (Path(napari_mm3.__file__).parent / "napari.yaml").read_text()
)
PYTHON_NAMES = [
    command["python_name"] for command in MANIFEST["contributions"]["commands"]
]


@pytest.mark.parametrize("python_name", PYTHON_NAMES, ids=PYTHON_NAMES)
def test_widget_imports(python_name: str):
    module_name, class_name = python_name.split(":")
    module = importlib.import_module(module_name)
    getattr(module, class_name)
