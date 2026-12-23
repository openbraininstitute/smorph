"""The neuron as a MorphIO morphology, built from its datasets: MorphIO does not read the file."""

from __future__ import annotations

import h5py
import morphio
import morphio.mut
import numpy as np
import pytest

import smorph
from _writer import SOMA, write_morph_file


def test_how_the_datasets_map_to_morphio(neuron):
    """Section ``i`` of smorph is section ``i`` of MorphIO. The fourth column of ``points`` is the diameter, and the
    soma is the points of the soma."""
    morphology = neuron.to_morphio()
    assert isinstance(morphology, morphio.Morphology)
    assert len(morphology.sections) == len(neuron.sections)
    for section in neuron.sections:
        built = morphology.section(section.index)
        np.testing.assert_allclose(built.points, section.xyz, rtol=1e-6)
        np.testing.assert_allclose(built.diameters, section.effective_radii * 2, rtol=1e-6)
        assert int(built.type) == int(section.type)
        assert built.is_root == section.is_root
        assert built.is_root or built.parent.id == section.parent
        assert [c.id for c in built.children] == [c.index for c in section.children]
    assert [r.id for r in morphology.root_sections] == [0, 2]
    # Four points: a contour.
    assert morphology.soma_type == morphio.SomaType.SOMA_SIMPLE_CONTOUR
    np.testing.assert_array_equal(morphology.soma.points, SOMA[:, :3])


def test_mutable(neuron):
    morphology = neuron.to_morphio(mutable=True)
    assert isinstance(morphology, morphio.mut.Morphology)
    assert len(morphology.root_sections) == 2
    assert isinstance(neuron.arbors.to_morphio(), morphio.Morphology)


def test_the_arbors_alone_have_no_soma(neuron):
    morphology = neuron.arbors.to_morphio()
    assert morphology.soma_type == morphio.SomaType.SOMA_UNDEFINED and len(morphology.soma.points) == 0
    assert len(morphology.sections) == 3


def test_a_neuron_without_arbors_has_no_morphology(files):
    with smorph.load(files["spines"]) as n:
        assert n.to_morphio() is None


def test_a_soma_of_one_point_is_a_single_point_soma(tmp_path):
    path = write_morph_file(tmp_path / "one.morph", soma_points=np.array([[1, 2, 3, 8]], dtype=np.float32))
    with smorph.load(path) as n:
        morphology = n.to_morphio()
        assert morphology.soma_type == morphio.SomaType.SOMA_SINGLE_POINT
        np.testing.assert_array_equal(morphology.soma.points, [[1, 2, 3]])
        np.testing.assert_array_equal(morphology.soma.diameters, [8])


@pytest.mark.parametrize("count", [0, 2])
def test_a_soma_of_two_points_is_rejected(tmp_path, count):
    """MorphIO takes one point, or three or more."""
    path = write_morph_file(tmp_path / "two.morph", soma_points=np.zeros((count, 4), dtype=np.float32))
    with smorph.load(path) as n, pytest.raises(smorph.FormatError, match="one point, or three or more"):
        n.to_morphio()


def test_a_neuron_without_a_soma_has_a_morphology_without_a_soma(tmp_path):
    with smorph.load(write_morph_file(tmp_path / "x.morph", soma=False)) as n:
        morphology = n.to_morphio()
        assert morphology.soma_type == morphio.SomaType.SOMA_UNDEFINED and len(morphology.sections) == 3


def test_compressed_datasets_are_read_and_converted(tmp_path):
    """MorphIO does not read the file, so no dataset has to be uncompressed."""
    plain = write_morph_file(tmp_path / "plain.morph")
    packed = write_morph_file(tmp_path / "packed.morph", compress=True)
    with h5py.File(packed) as f:
        assert f["morphology/cell/arbors/points"].compression == "gzip"
        assert f["morphology/cell/arbors/structure"].compression == "gzip"
    with smorph.load(plain) as a, smorph.load(packed) as b:
        assert smorph.validate(b) == []
        for x, y in zip(a.to_morphio().sections, b.to_morphio().sections, strict=True):
            np.testing.assert_array_equal(x.points, y.points)
            np.testing.assert_array_equal(x.diameters, y.diameters)


def test_the_neuron_is_converted_while_the_files_are_open_or_after_load_all(files):
    """The morphology is built from the datasets: a closed neuron has them only if they were read."""
    n = smorph.load(files["smorph"])
    n.close()
    with pytest.raises(ValueError, match="closed"):
        n.to_morphio()
    n = smorph.load(files["smorph"]).load_all()
    assert n.closed and len(n.to_morphio().sections) == 3
    n = smorph.load(files["smorph"])
    n.to_morphio()
    n.close()
    assert len(n.to_morphio().sections) == 3


def test_the_numbers_of_the_immutable_morphology_are_those_of_the_sections(files):
    """MorphIO numbers an immutable morphology depth-first, and the format stores the sections depth-first."""
    with smorph.load(files["smorph"]) as n:
        for built, section in zip(n.to_morphio().sections, n.sections, strict=True):
            assert built.id == section.index
            np.testing.assert_allclose(built.points, section.xyz)


def test_write_morphio_morphology_writes_every_format_morphio_reads(neuron, tmp_path):
    """HDF5 and ASC keep the sections; SWC is written without the unifurcation of the section 0 (MorphIO writes
    none), so it has one section fewer."""
    paths = neuron.write_morphio_morphology(tmp_path / "cell")
    assert paths == [tmp_path / "cell.h5", tmp_path / "cell.swc", tmp_path / "cell.asc"]
    counts = {}
    for path in paths:
        assert path.exists()
        read = morphio.Morphology(str(path))
        counts[path.suffix] = len(read.sections)
        assert len(read.root_sections) == 2
    assert counts == {".h5": 3, ".swc": 2, ".asc": 3}
    read = morphio.Morphology(str(paths[0]))
    for built, section in zip(read.sections, neuron.sections, strict=True):
        np.testing.assert_allclose(built.points, section.xyz, rtol=1e-6)
        np.testing.assert_allclose(built.diameters, section.effective_radii * 2, rtol=1e-6)
        assert int(built.type) == int(section.type)
    assert read.soma_type == morphio.SomaType.SOMA_SIMPLE_CONTOUR
    np.testing.assert_array_equal(read.soma.points, SOMA[:, :3])


def test_write_morphio_morphology_formats(neuron, tmp_path):
    assert neuron.write_morphio_morphology(tmp_path / "a", formats=["h5"]) == [tmp_path / "a.h5"]
    assert neuron.write_morphio_morphology(tmp_path / "b", formats=[".ASC"]) == [tmp_path / "b.asc"]
    with pytest.raises(ValueError, match="h5, swc, asc"):
        neuron.write_morphio_morphology(tmp_path / "c", formats=["txt"])
    assert not list(tmp_path.glob("c.*"))


def test_a_single_point_soma_is_written_as_swc_only(tmp_path):
    path = write_morph_file(tmp_path / "one.morph", soma_points=np.array([[1, 2, 3, 8]], dtype=np.float32))
    with smorph.load(path) as n:
        assert n.write_morphio_morphology(tmp_path / "one") == [tmp_path / "one.swc"]
        assert morphio.Morphology(str(tmp_path / "one.swc")).soma_type == morphio.SomaType.SOMA_SINGLE_POINT
        with pytest.raises(smorph.FormatError, match="only as SWC"):
            n.write_morphio_morphology(tmp_path / "two", formats=["h5"])


def test_a_neuron_without_a_soma_is_written(tmp_path):
    with smorph.load(write_morph_file(tmp_path / "x.morph", soma=False)) as n:
        paths = n.write_morphio_morphology(tmp_path / "x")
        assert len(paths) == 3 and all(p.exists() for p in paths)


def test_a_neuron_without_arbors_writes_nothing(files, tmp_path):
    with smorph.load(files["spines"]) as n, pytest.raises(ValueError, match="no arbors"):
        n.write_morphio_morphology(tmp_path / "x")


def test_the_arbors_alone_are_written_without_a_soma(neuron, tmp_path):
    paths = neuron.arbors.write_morphio_morphology(tmp_path / "arbors", formats=["h5"])
    assert morphio.Morphology(str(paths[0])).soma_type == morphio.SomaType.SOMA_UNDEFINED
