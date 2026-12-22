from __future__ import annotations

import numpy as np
import pytest

import smorph


def test_the_container_and_the_parts_hold_the_same_data(files):
    with smorph.load(files["smorph"]) as a, smorph.load(morph=files["morph"], spines=files["spines"]) as b:
        np.testing.assert_array_equal(a.arbors.profiles, b.arbors.profiles)
        np.testing.assert_array_equal(a.soma.vertices, b.soma.vertices)
        np.testing.assert_array_equal(a.spines.meshes.triangles, b.spines.meshes.triangles)
        np.testing.assert_array_equal(a.spines.types, b.spines.types)
        np.testing.assert_array_equal(a.spines.valid, b.spines.valid)


def test_context_manager_closes(files):
    with smorph.load(files["smorph"]) as n:
        assert not n.closed
    assert n.closed


def test_lazy_reads_need_the_file(files):
    n = smorph.load(files["smorph"])
    arbors, spines = n.arbors, n.spines
    points = arbors.points  # read while open: kept
    n.close()
    assert points.shape[0] == 11
    np.testing.assert_array_equal(arbors.points, points)
    with pytest.raises(ValueError, match="closed"):
        _ = arbors.diameters
    with pytest.raises(ValueError, match="closed"):
        _ = spines[0].mesh


def test_load_all(files):
    n = smorph.load(files["smorph"]).load_all()
    assert n.closed
    assert n.soma.vertices.shape == (4, 3)
    assert n.arbors.sections[0].diameters.shape == (4, 3)
    assert n.spines[0].mesh.number_triangles == 4
    assert n.spines[2].morphology.number_points == 2
    assert n.has_soma and n.has_arbors
    assert smorph.validate(n) == []


def test_slices_are_views_once_read(files):
    with smorph.load(files["spines"]) as n:
        whole = n.spines.meshes.vertices
        assert np.shares_memory(n.spines[2].mesh.vertices, whole)


def test_repr(neuron):
    assert repr(neuron) == "Neuron('cell', soma, arbors, spines)"
    assert "Spines(3 spines" in repr(neuron.spines)
    assert repr(neuron.arbors.sections[1]).startswith("Section(1, type=basal_dendrite")


def test_sections_of_the_neuron(files):
    with smorph.load(files["smorph"]) as n:
        assert n.sections is n.arbors.sections
        assert n.sections[1] == n.arbors.sections[1]
    with smorph.load(files["spines"]) as n:
        assert n.arbors is None and n.sections is None


def test_a_missing_name_after_load_all_is_a_key_error(files):
    """A loaded neuron has no file to read: a name that the file lacks is a KeyError, not "the file is closed"."""
    n = smorph.load(files["smorph"]).load_all()
    group = n.arbors._group
    assert group.preloaded
    for call in (
        lambda: group.read("nope"),
        lambda: group.shape("nope"),
        lambda: group.rows("nope", 0, 1),
        lambda: group.row("nope", 0),
        lambda: group.attributes("nope"),
        lambda: group.child("nope"),
    ):
        with pytest.raises(KeyError, match="nope"):
            call()
    assert "nope" not in group
    assert group.shape("profile_status") == (n.arbors.number_detail_rows,)
    # An open file that is then closed (no load_all) still says so.
    m = smorph.load(files["smorph"])
    arbors = m.arbors
    m.close()
    with pytest.raises(ValueError, match="closed"):
        arbors._group.read("profiles")
