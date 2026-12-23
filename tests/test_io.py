from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

import smorph
from _writer import write_morph_file, write_smorph_file, write_spines_file
from smorph import FormatError
from smorph._io import REQUIRED_MEMBERS


def test_load_smorph(files):
    with smorph.load(files["smorph"]) as n:
        assert n.name == "cell"
        assert n.has_soma and n.has_arbors and n.has_spines
        assert n.smorph_version == (1, 0)
        assert n.paths == [files["smorph"]]


def test_load_one_part(files):
    with smorph.load(files["morph"]) as n:
        assert n.spines is None and n.arbors is not None and n.soma is not None
    with smorph.load(files["spines"]) as n:
        assert n.spines is not None and n.arbors is None and n.soma is None
        assert n.smorph_version == (1, 0)


def test_the_content_is_read_from_the_groups_not_the_extension(files, tmp_path):
    renamed = tmp_path / "renamed.morph"
    shutil.copy(files["spines"], renamed)
    with smorph.load(renamed) as n:
        assert n.has_spines and not n.has_arbors


def test_parts_must_have_their_group(files):
    with pytest.raises(FormatError, match="no \\[ /morphology \\] group"):
        smorph.load(morph=files["spines"])
    with pytest.raises(FormatError, match="no \\[ /spines \\] group"):
        smorph.load(spines=files["morph"])


def test_parts_of_different_neurons(files, tmp_path):
    other = write_spines_file(tmp_path / "other.spines", neuron="other")
    with pytest.raises(FormatError, match="different neurons"):
        smorph.load(morph=files["morph"], spines=other)


def test_a_container_is_not_a_part(files):
    with pytest.raises(FormatError, match="has a \\[ /morphology \\] group"):
        smorph.load(morph=files["morph"], spines=files["smorph"])


def test_parts_of_different_versions(files, tmp_path):
    other = write_spines_file(tmp_path / "other.spines")
    with h5py.File(other, "a") as f:
        f.attrs["smorph_version"] = [1, 3]
    with pytest.raises(FormatError, match="different smorph versions"):
        smorph.load(morph=files["morph"], spines=other)


def test_two_files_with_the_morphology(files):
    opened = [smorph._io.open_file(files["morph"]), smorph._io.open_file(files["smorph"])]
    try:
        with pytest.raises(FormatError, match="More than one file"):
            smorph.Neuron(opened)
    finally:
        for f in opened:
            f.file.close()


def test_a_file_without_smorph_version_is_an_error(tmp_path, files):
    for name in ("morph", "spines", "smorph"):
        path = tmp_path / f"copy.{name}"
        shutil.copy(files[name], path)
        with h5py.File(path, "a") as f:
            del f.attrs["smorph_version"]
            f.attrs["format"] = "smorph"
            f.attrs["version"] = [1, 0]
        with pytest.raises(FormatError, match="no \\[ smorph_version \\] attribute"):
            smorph.load(path)


@pytest.mark.parametrize("value", [[1, 0, 2], [1], np.uint32(1), "1.0", b"1.0", [1.0, 0.0], [], [[1, 0]]])
def test_a_malformed_smorph_version(tmp_path, value):
    path = write_morph_file(tmp_path / "x.morph")
    with h5py.File(path, "a") as f:
        f.attrs["smorph_version"] = value
    with pytest.raises(FormatError, match="not two integers"):
        smorph.load(path)


def test_unsupported_major_version(tmp_path):
    path = write_morph_file(tmp_path / "x.morph", version=(2, 0))
    with pytest.raises(FormatError, match="major version 1"):
        smorph.load(path)


def test_a_minor_version_is_accepted(tmp_path):
    with smorph.load(write_morph_file(tmp_path / "x.morph", version=(1, 7))) as n:
        assert n.smorph_version == (1, 7)


def test_not_hdf5_and_missing(tmp_path):
    path = tmp_path / "x.smorph"
    path.write_text("not hdf5")
    with pytest.raises(FormatError, match="not an HDF5 file"):
        smorph.load(path)
    with pytest.raises(FileNotFoundError):
        smorph.load(tmp_path / "missing.smorph")


def test_missing_group(tmp_path):
    path = tmp_path / "x.morph"
    with h5py.File(path, "w") as f:
        f.attrs["smorph_version"] = [1, 0]
    with pytest.raises(FormatError, match="neither"):
        smorph.load(path)


def test_container_without_spines(tmp_path, files):
    path = write_smorph_file(tmp_path / "alone.smorph", files["morph"], None)
    with smorph.load(path) as n:
        assert n.spines is None and n.arbors is not None


def test_morphology_without_soma(tmp_path):
    with smorph.load(write_morph_file(tmp_path / "x.morph", soma=False)) as n:
        assert n.soma is None and n.arbors is not None


def test_a_morphology_in_the_layout_without_arbors_and_soma_groups_is_a_format_error(files, tmp_path):
    """The points and the structure were once in ``/morphology/<neuron>``: the file says where they are now."""
    old = tmp_path / "old.morph"
    shutil.copy(files["morph"], old)
    with h5py.File(old, "r+") as f:
        f["morphology/cell/points"] = f["morphology/cell/arbors/points"][:]
    with pytest.raises(FormatError, match=r"/morphology/cell/points \]: the arbors are in .*/arbors"):
        smorph.load(old)


def test_a_soma_without_a_mesh(tmp_path):
    """The soma is its points; the mesh (``/morphology/detail/soma``) is optional."""
    with smorph.load(write_morph_file(tmp_path / "x.morph", mesh=False)) as n:
        assert n.soma is not None and n.has_soma and not n.soma.has_mesh
        assert n.soma.points.shape == (4, 4) and repr(n.soma) == "Soma(points=4)"
        for name in ("vertices", "triangles"):
            with pytest.raises(FormatError, match="no soma mesh"):
                getattr(n.soma, name)
        assert smorph.validate(n) == []


def test_arguments():
    with pytest.raises(TypeError):
        smorph.load()
    with pytest.raises(TypeError):
        smorph.load("a.smorph", morph="b.morph")


def test_load_prefix(files, tmp_path: Path):
    with smorph.load_prefix(files["directory"], "cell") as n:
        assert n.paths == [files["smorph"]]
    files["smorph"].unlink()
    with smorph.load_prefix(files["directory"], "cell") as n:
        assert n.paths == [files["morph"], files["spines"]]
    files["spines"].unlink()
    with smorph.load_prefix(files["directory"], "cell") as n:
        assert n.paths == [files["morph"]] and n.spines is None
    with pytest.raises(FileNotFoundError):
        smorph.load_prefix(files["directory"], "nothing")


@pytest.mark.parametrize(
    ("part", "member", "group"),
    [
        ("spines", "meshes/vertices", "/spines"),
        ("spines", "skeleton_reference_frames", "/spines"),
        ("morph", "morphology/cell/arbors/structure", "/morphology/cell/arbors"),
        ("morph", "morphology/cell/arbors/points", "/morphology/cell/arbors"),
        ("morph", "morphology/cell/soma/points", "/morphology/cell/soma"),
        ("morph", "morphology/detail/arbors/diameters", "/morphology/detail/arbors"),
        ("morph", "morphology/detail/soma/mesh/triangles", "/morphology/detail/soma"),
    ],
)
def test_a_missing_member_is_a_format_error_when_opening(files, tmp_path, part, member, group):
    broken = tmp_path / f"broken.{part}"
    shutil.copy(files[part], broken)
    with h5py.File(broken, "r+") as f:
        del f[member if part == "morph" else f"spines/{member}"]
    missing = member[len(group) :] if part == "morph" else member  # the member, relative to its group
    with pytest.raises(FormatError, match=rf"has \[ {group} \] without \[ .*{missing}"):
        smorph.load(broken)


def test_a_file_that_is_not_hdf5_or_has_a_foreign_major_version_is_a_format_error(files, tmp_path):
    text = tmp_path / "text.morph"
    text.write_text("not hdf5")
    with pytest.raises(FormatError, match="not an HDF5 file"):
        smorph.load(text)
    foreign = tmp_path / "foreign.morph"
    shutil.copy(files["morph"], foreign)
    with h5py.File(foreign, "r+") as f:
        f.attrs["smorph_version"] = [9, 0]
    with pytest.raises(FormatError, match="major version"):
        smorph.load(foreign)


def test_a_part_without_the_neuron_attribute_is_not_of_the_same_neuron_as_a_named_one(files, tmp_path):
    unnamed = write_spines_file(tmp_path / "unnamed.spines")
    with h5py.File(unnamed, "a") as f:
        del f.attrs["neuron"]
    with pytest.raises(FormatError, match="different neurons"):
        smorph.load(morph=files["morph"], spines=unnamed)
    with smorph.load(unnamed) as n:
        assert n.name is None


def test_the_morphology_group_is_named_after_the_neuron(files):
    with h5py.File(files["morph"], "r") as f:
        assert set(f["morphology"]) == {"cell", "detail"} and f.attrs["neuron"] == "cell"
    with smorph.load(files["morph"]) as n:
        assert n.has_arbors and n.arbors.points.shape[0] > 0


def test_a_morphology_group_that_is_not_named_after_the_neuron_is_a_format_error(files, tmp_path):
    broken = tmp_path / "renamed.morph"
    shutil.copy(files["morph"], broken)
    with h5py.File(broken, "r+") as f:
        f["morphology"].move("cell", "neuron")
    with pytest.raises(FormatError, match=r"has no \[ /morphology/cell \] group"):
        smorph.load(broken)


def test_a_morphology_without_the_neuron_attribute_is_a_format_error(files, tmp_path):
    broken = tmp_path / "anonymous.morph"
    shutil.copy(files["morph"], broken)
    with h5py.File(broken, "r+") as f:
        del f.attrs["neuron"]
    with pytest.raises(FormatError, match="no \\[ neuron \\] attribute"):
        smorph.load(broken)


def _keep_only_required_members(path: Path, neuron: str) -> None:
    """Deletes every dataset of the file that is not in ``REQUIRED_MEMBERS``."""
    from smorph._io import REQUIRED_MEMBERS

    required = {
        f"{template.format(neuron=neuron)}/{member}"
        for template, members in REQUIRED_MEMBERS.items()
        for member in members
    }
    with h5py.File(path, "r+") as f:
        datasets = []
        f.visititems(lambda name, item: datasets.append(name) if isinstance(item, h5py.Dataset) else None)
        for name in datasets:
            if not any(name == r or name.startswith(f"{r}/") for r in required):
                del f[name]


def test_a_file_with_only_the_required_members_loads_and_validates(files):
    for part in ("morph", "spines"):
        _keep_only_required_members(files[part], "cell")
    with smorph.load(morph=files["morph"], spines=files["spines"]) as n:
        n.load_all()
        assert smorph.validate(n) == []
        if n.spines is not None:
            assert n.spines[0].origin.shape == (3,)


@pytest.mark.parametrize("member", REQUIRED_MEMBERS["spines"])
def test_a_missing_spine_dataset_is_a_format_error_when_opening(files, tmp_path, member):
    broken = tmp_path / "broken.spines"
    shutil.copy(files["spines"], broken)
    with h5py.File(broken, "r+") as f:
        del f[f"spines/{member}"]
    with pytest.raises(FormatError, match=rf"without \[ .*{member}"):
        smorph.load(broken)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("detail", "group of the details"),
        ("a/b", r"has a \[ / \]"),
        ("/cell", r"has a \[ / \]"),
        ("cell/", r"has a \[ / \]"),
    ],
)
def test_a_neuron_name_must_not_be_a_path_or_the_details(tmp_path, name, message):
    path = write_morph_file(tmp_path / "x.morph")
    with h5py.File(path, "a") as f:
        f.attrs["neuron"] = name
    with pytest.raises(FormatError, match=message):
        smorph.load(path)


def test_a_neuron_name_must_be_a_string(tmp_path):
    path = write_morph_file(tmp_path / "x.morph")
    with h5py.File(path, "a") as f:
        f.attrs["neuron"] = [1, 2]
    with pytest.raises(FormatError, match="not a string"):
        smorph.load(path)


def test_a_name_like_the_others_is_fine(tmp_path):
    path = write_morph_file(tmp_path / "x.morph", neuron="864691134886335738")
    with smorph.load(path) as n:
        assert n.name == "864691134886335738" and n.has_arbors


def test_load_directory_uses_the_name_of_the_directory(tmp_path: Path):
    directory = tmp_path / "864691134886335738"
    directory.mkdir()
    morph = write_morph_file(directory / "864691134886335738.morph")
    spines = write_spines_file(directory / "864691134886335738.spines")
    # The files of other prefixes are not the neuron of the directory.
    write_morph_file(directory / "other.morph")
    with smorph.load_directory(directory) as n:
        assert n.paths == [morph, spines] and n.has_arbors and n.has_spines
    with smorph.load_directory(str(directory) + "/") as n:  # a trailing separator
        assert n.paths == [morph, spines]
    write_smorph_file(directory / "864691134886335738.smorph", morph, spines)
    with smorph.load_directory(directory, validate=True) as n:  # the container comes first
        assert [p.suffix for p in n.paths] == [".smorph"]
    spines.unlink()
    (directory / "864691134886335738.smorph").unlink()
    with smorph.load_directory(directory) as n:
        assert n.paths == [morph] and n.spines is None


def test_load_directory_errors(tmp_path: Path):
    with pytest.raises(NotADirectoryError):
        smorph.load_directory(tmp_path / "missing")
    empty = tmp_path / "cell"
    empty.mkdir()
    write_morph_file(empty / "other.morph")
    with pytest.raises(FileNotFoundError, match=r"No \[ cell\.smorph \]"):
        smorph.load_directory(empty)
