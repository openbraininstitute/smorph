from __future__ import annotations

import numpy as np
import pytest

import smorph
from _writer import SOMA, STATUS, M, N
from smorph import DENDRITES, SectionType


def test_counts(neuron):
    a = neuron.arbors
    # The soma is neither a section nor a sample: the arrays have no row for it.
    assert (a.number_samples, a.number_sections) == (N, M) == (9, 3)
    assert int(a.has_profile.sum()) == 7 and int((a.profile_status == smorph.INTERPOLATED).sum()) == 1
    assert a.ring_points == 16 and a.smoothing_radius == 3


def test_per_sample_arrays(neuron):
    a = neuron.arbors
    assert a.points.shape == (N, 4) and a.xyz.shape == (N, 3)
    np.testing.assert_array_equal(a.effective_diameters, a.points[:, 3])
    np.testing.assert_array_equal(a.effective_radii, a.points[:, 3] / 2)
    # The details have the rows of the samples: row ``i`` of each is the sample ``i`` of ``points``.
    assert a.diameters.shape == (N, 3) and a.profiles.shape == (N, 16, 3) and a.ellipses.shape == (N, 12)
    for name in ("profile_status", "perimeter", "path_distances_from_section_start"):
        assert getattr(a, name).shape == (N,)
    np.testing.assert_array_equal(a.has_profile, np.array(STATUS) != 0)
    assert np.isnan(a.profiles[~a.has_profile]).all()
    assert not np.isnan(a.diameters).any() and not np.isnan(a.path_distances_from_section_start).any()
    assert a.dataset_attributes("diameters")["columns"] == "minimum,maximum,mean"
    assert not hasattr(a, "radii")
    assert not hasattr(a, "node_index") and not hasattr(a, "soma_contour") and not hasattr(a, "detail_row")
    assert a.dataset_attributes("points")["columns"] == "x,y,z,diameter"
    assert "smoothing_radius" in a.attributes


def test_ellipse_columns(neuron):
    a = neuron.arbors
    i = 2  # a sample with a profile: the row of points is the row of the details
    np.testing.assert_array_equal(a.tangents[i], [1, 0, 0])
    np.testing.assert_array_equal(a.normals[i], [0, 1, 0])
    np.testing.assert_array_equal(a.ellipse_column("center")[i], a.xyz[i])


def test_sections(neuron):
    """The sections are numbered as MorphIO numbers them: section ``i`` is row ``i`` of ``structure``."""
    a = neuron.arbors
    sections = a.sections
    assert len(sections) == 3 and list(sections.indices) == [0, 1, 2]
    first, second, axon = sections
    assert (first.index, second.index, axon.index) == (0, 1, 2)
    assert first.sample_range == (0, 4) and first.type_name == "basal_dendrite" and first.is_root
    assert first.parent == -1 and first.parent_section is None and first.type is SectionType.BASAL_DENDRITE
    assert second.parent == 0 and second.parent_section == first and not second.is_root and second.is_terminal
    assert axon.sample_range == (7, 9) and axon.type == 2 and axon.parent == -1
    assert not hasattr(first, "is_soma")
    assert first.children == [second] and first.number_children == 1 and not first.is_terminal
    assert not hasattr(first, "node_index")
    np.testing.assert_array_equal(first.diameters, a.diameters[0:4])
    np.testing.assert_array_equal(first.xyz, a.xyz[0:4])
    np.testing.assert_array_equal(first.ellipses, a.ellipses[:4])
    np.testing.assert_array_equal(axon.profile_status, [0, 1])
    assert first.path_distances_from_section_start[-1] == 3.0
    assert sections[0] == first and sections[-1] == axon and sections[-3] == first
    assert [s.index for s in sections[1:3]] == [1, 2] and [s.index for s in sections[:]] == [0, 1, 2]
    assert first in sections and 2 in sections and 3 not in sections and -1 not in sections
    for number in (3, -4):
        with pytest.raises(IndexError, match="numbered from 0"):
            sections[number]


def test_the_arrays_of_the_sections_have_a_row_per_section(neuron):
    """Row ``i`` of ``structure`` is the section ``i``: there is no soma row, and the parent of a root is -1."""
    a = neuron.arbors
    np.testing.assert_array_equal(a.section_parents, [-1, 0, -1])
    np.testing.assert_array_equal(a.section_types, [3, 3, 2])
    np.testing.assert_array_equal(a.section_offsets, [0, 4, 7])
    assert len(a.section_offsets) == len(a.section_branch) == a.number_sections == 3
    for section in a.sections:
        assert a.section_types[section.index] == int(section.type)
        assert section.parent == int(a.section_parents[section.index])
        assert section.branch == int(a.section_branch[section.index])


def test_the_soma_is_not_in_the_arbors(neuron):
    a = neuron.arbors
    # No soma row in ``structure`` and no soma point in ``points``: the first section starts at the first sample.
    assert a.sections[0].sample_range == (0, 4) and a.section_offsets[0] == 0
    assert 1 not in a.section_types
    np.testing.assert_array_equal(neuron.soma.points, SOMA)
    assert not hasattr(a, "soma_node_center")


def test_section_lookups(neuron):
    a = neuron.arbors
    assert [s.index for s in a.sections.of_type("basal_dendrite")] == [0, 1]
    assert [s.index for s in a.sections.of_type(2)] == [2]
    assert [s.index for s in a.sections.of_type(SectionType.AXON)] == [2]
    assert [s.index for s in a.sections.of_type(DENDRITES)] == [0, 1]
    assert [s.index for s in a.sections.of_type(None)] == [0, 1, 2]
    assert a.sections.of_type(SectionType.UNDEFINED) == []
    for wrong in ("dendrite", "soma", SectionType.SOMA):
        with pytest.raises(ValueError):
            a.sections.of_type(wrong)
    assert [a.section_of_sample(i) for i in (0, 3, 4, 6, 7, 8)] == [0, 0, 1, 1, 2, 2]
    with pytest.raises(IndexError):
        a.section_of_sample(N)
    assert a.section_of_branch(11) == 1 and a.section_of_branch(99) is None
    assert a.section_children(0) == [1] and a.section_children(1) == [] and a.section_children(2) == []
    assert a.section_range(2) == (7, 9)


def test_a_section_is_numbered_from_zero(neuron):
    for number in (-1, 3):
        with pytest.raises(IndexError, match="numbered from 0"):
            smorph.Section(neuron.arbors, number)
        with pytest.raises(IndexError, match="numbered from 0"):
            neuron.arbors.section_range(number)
        with pytest.raises(IndexError, match="numbered from 0"):
            neuron.arbors.section_children(number)
    assert smorph.Section(neuron.arbors, 0) == neuron.sections[0]


def test_a_section_of_type_undefined_is_a_section(files):
    """MorphIO's code 0 is a valid type of a section, and of an arbor."""
    import h5py

    with h5py.File(files["morph"], "r+") as f:
        f["morphology/cell/arbors/structure"][2, 1] = 0  # the root of the axon: a branch of no known type
    with smorph.load(files["morph"]) as n:
        section = n.sections[2]
        assert section.type is SectionType.UNDEFINED and section.type_name == "undefined"
        assert n.sections.of_type(SectionType.UNDEFINED) == [section]
        assert section in n.sections.of_type(None) and section not in n.sections.of_type(SectionType.AXON)
        assert smorph.validate(n) == []
    assert SectionType.UNDEFINED == 0 and SectionType.UNDEFINED in smorph.ARBOR_TYPES
    assert SectionType.parse("undefined") is SectionType.UNDEFINED and SectionType.codes("undefined") == (0,)
    assert smorph.SECTION_TYPES[0] == "undefined" and SectionType.UNDEFINED.label == "undefined"


def test_the_codes_of_the_arrays_are_section_types(files):
    """``arbors.section_types`` holds np.int64: they are accepted wherever a type is."""
    assert SectionType.parse(np.int64(3)) is SectionType.BASAL_DENDRITE
    assert SectionType.parse(np.uint8(2)) is SectionType.AXON
    assert SectionType.codes(np.int64(3)) == (3,)
    assert SectionType.codes(np.array([3, 4])) == (3, 4)
    for bad in (np.int64(9), np.bool_(True), np.float64(3.0)):
        with pytest.raises(ValueError, match="Unknown section type"):
            SectionType.parse(bad)
    with smorph.load(files["morph"]) as n:
        for code in np.unique(n.arbors.section_types):
            assert n.sections.of_type(code) == n.sections.of_type(SectionType(int(code)))


def test_the_cached_arrays_are_read_only(files):
    """The arrays that the readers keep are shared: a write would persist for every later read."""
    with smorph.load(files["smorph"]) as n:
        arbors = n.arbors
        before = arbors.points.copy()
        for array in (
            arbors.points,
            arbors.xyz,
            arbors.structure,
            arbors.profiles,
            arbors.has_profile,
            arbors.section_stops,
        ):
            assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arbors.points[1, 0] = 999
        np.testing.assert_array_equal(arbors.points, before)
        assert arbors.points.copy().flags.writeable  # a copy is the way to change one
        assert not n.soma.vertices.flags.writeable and not n.spines.table["valid"].flags.writeable
        assert not n.spines[0].rotation_quaternion.flags.writeable


def test_get_returns_the_section_or_none(files):
    with smorph.load(files["smorph"]) as n:
        sections = n.sections
        last = len(sections) - 1
        assert sections.get(0).index == 0 and sections.get(last).index == last
        assert sections.get(np.int64(0)).index == 0
        for outside in (len(sections), 99, -1, -len(sections)):
            assert sections.get(outside) is None
        for bad in (0.5, "0", None, True):
            with pytest.raises(TypeError, match="integers"):
                sections.get(bad)
