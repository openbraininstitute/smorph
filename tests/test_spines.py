from __future__ import annotations

from functools import cached_property

import morphio
import numpy as np
import pytest

import smorph
from _checks import assert_the_attachment_is_on_the_arbors
from smorph._spines import BASE, HEAD, NECK, UNDEFINED, rotation_matrix


def test_collection(neuron):
    spines = neuron.spines
    assert len(spines) == 3 and spines.number_spines_with_mesh == 2
    assert spines.frame == "local" and spines.attributes["units"] == "micrometers"
    assert "number_spines_with_mesh" not in spines.attributes
    assert spines[-1].index == 2 and [s.index for s in spines[:2]] == [0, 1]
    with pytest.raises(IndexError):
        spines[3]


def test_table(neuron):
    table = neuron.spines.table
    assert list(table["type"]) == ["mushroom", "slender", "stubby"]
    assert table["type"].dtype.kind == "U"
    assert list(table["type_letter"]) == ["m", "l", "s"]
    np.testing.assert_array_equal(table["valid"], [True, False, True])
    assert list(table["invalidity"]) == ["valid", "no_mesh", "valid"]
    np.testing.assert_array_equal(table["invalidity_code"], [0, 1, 0])
    # The number among the spines with a mesh, derived from the offsets.
    np.testing.assert_array_equal(table["mesh_index"], [0, -1, 1])


def test_spine_record(neuron):
    spine = neuron.spines[0]
    assert (spine.type, spine.type_letter, spine.valid, spine.mesh_index) == ("mushroom", "m", True, 0)
    assert spine.morphology.number_terminals == 1
    assert spine.bounds["obb/extents"][0] == pytest.approx(2.0)
    assert spine.flatness == pytest.approx(1.2)
    assert (spine.invalidity, spine.invalidity_code) == ("valid", 0)
    assert neuron.spines[1].invalidity == "no_mesh"
    assert spine.record()["type"] == "mushroom"


def test_a_spine_without_data_has_NaN_values(neuron):
    spine = neuron.spines[1]
    assert spine.morphology is None and spine.skeleton_reference_frame is None and spine.mesh is None
    assert np.isnan(spine.bounds["obb/extents"]).all() and np.isnan(spine.bounds["aabb"]).all()
    assert np.isnan(spine.flatness) and np.isnan(spine.length)
    assert np.isnan(spine.aabb).all()


def test_the_rows_of_the_groups(neuron):
    spine = neuron.spines[0]
    assert spine.properties["type"] == "m" and spine.properties["invalidity"] == 0
    assert set(spine.properties) == {"type", "invalidity"}
    assert set(spine.attachment) == {
        "afferent_section_id",
        "afferent_section_pos",
        "afferent_segment_id",
        "afferent_segment_offset",
        *(f"afferent_{kind}_{axis}" for kind in ("center", "surface") for axis in "xyz"),
        "rotation_quaternion",
    }
    np.testing.assert_allclose(spine.attachment["rotation_quaternion"], [0, 0, 0, 1])
    assert spine.attachment["afferent_section_id"] == 1
    assert set(neuron.spines.properties) == {"type", "invalidity"}
    np.testing.assert_array_equal(neuron.spines.attachment["afferent_section_id"], [1, -1, 2])


def test_attachment_with_the_names_of_sonata(neuron):
    spines = neuron.spines
    spine = spines[0]
    assert (spine.afferent_section_id, spine.afferent_segment_id) == (1, 1)
    assert spine.afferent_section_pos == pytest.approx(0.5) and spine.afferent_segment_offset == pytest.approx(0.5)
    np.testing.assert_allclose([spine.afferent_center_x, spine.afferent_center_y, spine.afferent_center_z], [3.5, 2, 0])
    np.testing.assert_allclose(
        [spine.afferent_surface_x, spine.afferent_surface_y, spine.afferent_surface_z], [3.5, 2, 0.5]
    )
    np.testing.assert_array_equal(spines.afferent_section_id, [1, -1, 2])
    np.testing.assert_array_equal(spines.afferent_segment_id, [1, -1, 0])
    # A spine that is not on the morphology: -1 for an id, NaN for a measure, but a surface point.
    off = spines[1]
    assert (off.afferent_section_id, off.afferent_segment_id) == (-1, -1)
    assert np.isnan([off.afferent_section_pos, off.afferent_segment_offset, off.afferent_center_x]).all()
    assert np.isnan(off.path_distance_to_soma) and not np.isnan(off.afferent_surface_z)


def test_the_section_of_a_spine_is_the_sonata_id_minus_one(neuron):
    """The SONATA id is the row of ``structure`` (the soma is 0), and the sections are numbered without the soma:
    ``neuron.sections[afferent_section_id - 1]``, as ``morphology.section(afferent_section_id - 1)`` of MorphIO."""
    for spine in neuron.spines.filter(has_mesh=True):
        section = neuron.sections[spine.afferent_section_id - 1]
        assert section.type_name == "basal_dendrite"
        assert spine.afferent_segment_id < section.number_samples - 1
        assert 0 <= spine.afferent_section_pos <= 1
        # The section of MorphIO of the same number is the same section.
        assert neuron.to_morphio().section(spine.afferent_section_id - 1).type == morphio.SectionType.basal_dendrite


def test_the_attachment_is_on_the_segment_of_the_section(neuron):
    """Across the arbors and the spines (no invariant sees it): see ``_checks``."""
    assert_the_attachment_is_on_the_arbors(neuron, neuron.spines.filter(has_mesh=True))


def test_the_frame_of_the_spine(neuron):
    spine = neuron.spines[0]
    np.testing.assert_allclose(spine.rotation, np.eye(3))
    np.testing.assert_allclose(spine.origin, [3.5, 2, 0.5])  # afferent_surface
    np.testing.assert_allclose(spine.to_neuron_frame([[0, 1, 0]]), [[3.5, 3, 0.5]])


def test_rotation_matrix():
    half = np.sqrt(0.5)
    np.testing.assert_allclose(rotation_matrix([0, 0, half, half]) @ [0, 1, 0], [-1, 0, 0], atol=1e-12)


def test_bounds(neuron):
    spine = neuron.spines[0]
    bounds = spine.bounds
    np.testing.assert_allclose(bounds["aabb"], [0, 0, 0, 1, 2, 0])
    np.testing.assert_allclose(bounds["obb/extents"], [2, 1, 0])
    assert bounds["obb/axes"].shape == (3, 3)
    assert spine.length == pytest.approx(2.0)
    np.testing.assert_allclose(neuron.spines.lengths, [2.0, np.nan, 1.0])


def test_filter(neuron):
    spines = neuron.spines
    assert [s.index for s in spines.filter(has_mesh=True)] == [0, 2]
    assert [s.index for s in spines.filter(has_mesh=False)] == [1]
    assert [s.index for s in spines.filter(type=["stubby", "slender"])] == [1, 2]
    assert [s.index for s in spines.filter(type="mushroom", valid=True)] == [0]
    assert spines.filter(valid=False, has_mesh=True) == []


def test_mesh_and_its_regions(neuron):
    mesh = neuron.spines[0].mesh
    assert (mesh.number_vertices, mesh.number_triangles) == (5, 4)
    assert mesh.region_names == ("undefined", "base", "neck", "head")
    # The structure of the spine: the face offsets local to it, and the parents local to it.
    np.testing.assert_array_equal(mesh.structure, [[0, NECK, -1], [2, HEAD, 0]])
    neck, head = mesh.regions
    assert (neck.type, neck.type_name, neck.face_range, neck.number_triangles) == (NECK, "neck", (0, 2), 2)
    assert (head.type_name, head.face_range, head.parent, head.is_root) == ("head", (2, 4), 0, False)
    assert neck.is_root and neck.parent_region is None
    assert head.parent_region.index == neck.index and [c.index for c in neck.children] == [head.index]
    np.testing.assert_array_equal(head.triangles, mesh.triangles[2:4])
    np.testing.assert_array_equal(mesh.triangle_regions, [NECK, NECK, HEAD, HEAD])
    assert mesh.region(1).type == HEAD and mesh.region(-1).index == 1
    assert [r.index for r in mesh.regions_of(HEAD)] == [1] and [r.index for r in mesh.regions_of("neck")] == [0]
    assert mesh.regions_of(BASE) == []
    with pytest.raises(IndexError):
        mesh.region(2)
    with pytest.raises(ValueError, match="Unknown region"):
        mesh.regions_of("tip")


def test_the_mesh_of_another_spine_has_local_indices_and_offsets(neuron):
    second = neuron.spines[2].mesh
    assert second.triangles.max() < second.number_vertices  # local vertex indices
    np.testing.assert_array_equal(second.vertices, neuron.spines.meshes.vertices[5:9])
    np.testing.assert_array_equal(second.structure, [[0, HEAD, -1]])  # the global row 3, made local to the spine
    assert neuron.spines[1].mesh is None and not neuron.spines[1].has_mesh


def test_skeleton_reference_frame(neuron):
    # The slender spine has the placeholder point only.
    assert neuron.spines[1].skeleton_reference_frame is None and not neuron.spines[1].has_skeleton_reference_frame
    frame = neuron.spines[2].skeleton_reference_frame
    assert (frame.first_point, frame.first_section) == (4, 2)
    assert frame.points.shape == (2, 4) and frame.diameter.tolist() == pytest.approx([0.6, 0.6])
    (section,) = frame.sections
    assert (section.stop, section.parent, section.is_terminal) == (2, -1, True)
    np.testing.assert_array_equal(section.xyz, frame.xyz)
    np.testing.assert_array_equal(section.diameter, frame.diameter)
    assert frame.number_sections == 1 and frame.section_parents.tolist() == [-1]


def test_morphology(neuron):
    assert neuron.spines[1].morphology is None and not neuron.spines[1].has_profiles
    m = neuron.spines[0].morphology
    assert m.number_points == 4 and m.number_sections == 2 and m.number_terminals == 1
    np.testing.assert_array_equal(m.section_parents, [-1, 0])
    np.testing.assert_array_equal(m.section_types, [NECK, HEAD])
    np.testing.assert_array_equal(m.section_terminal, [False, True])
    neck, head = m.sections
    assert (neck.type, neck.type_name, neck.stop, head.type_name, head.stop) == (NECK, "neck", 2, "head", 4)
    assert head.is_terminal and not neck.is_terminal and head.parent == 0 and neck.parent == -1
    np.testing.assert_array_equal(head.regions, [HEAD, HEAD])
    np.testing.assert_array_equal(m.points_of(NECK), [0, 1])
    assert m.profiles.shape == (4, 16, 3) and head.profiles.shape == (2, 16, 3)
    np.testing.assert_allclose(m.minor_axes, np.tile([0, 0, -1], (4, 1)))
    # The fourth column of points is the effective diameter; the three diameters are those of the profile.
    np.testing.assert_array_equal(m.diameter, m.points[:, 3])
    np.testing.assert_allclose(m.diameters[:, 2], m.diameter)
    np.testing.assert_allclose(head.path_distances_from_section_start, [0, 0.4])
    np.testing.assert_allclose(head.perimeters, np.pi * head.diameter)
    # The second spine with profiles: global rows made local, after the placeholder of spine 1.
    other = neuron.spines[2].morphology
    assert (other.first_point, other.first_section) == (5, 3)
    assert other.sections[0].parent == -1 and other.sections[0].type == HEAD


def test_a_spine_without_profiles_is_a_single_section_of_type_undefined(neuron):
    structure = neuron.spines.morphologies.structure
    assert structure[2].tolist() == [4, UNDEFINED, -1]  # the placeholder of spine 1: one section of type 0
    assert neuron.spines.morphologies.is_empty(1) and not neuron.spines.morphologies.is_empty(0)


def test_whole_groups(neuron):
    spines = neuron.spines
    assert spines.meshes.vertices.shape == (9, 3)
    np.testing.assert_array_equal(spines.meshes.has_mesh, [True, False, True])
    assert spines.meshes.structure.shape == (4, 3)
    np.testing.assert_array_equal(spines.meshes.roots, [0, 2, 3])
    np.testing.assert_array_equal(spines.meshes.region_offsets, [0, 2, 3, 4])
    assert spines.skeleton_reference_frames.structure.shape == (3, 2)
    np.testing.assert_array_equal(spines.skeleton_reference_frames.roots, [0, 1, 2])
    assert spines.morphologies.points.shape == (7, 4)
    assert spines.morphologies.regions[4] == UNDEFINED
    np.testing.assert_array_equal(spines.morphologies.row_offsets, [0, 4, 5, 7])
    np.testing.assert_array_equal(spines.morphologies.section_offsets, [0, 2, 3, 4])
    assert spines.morphologies.ring_points == 16
    with pytest.raises(KeyError):
        spines.morphologies.point_dataset("structure")


def test_the_stored_values_of_a_spine_are_properties(neuron):
    spines = neuron.spines
    spine = spines[0]
    np.testing.assert_array_equal(spine.obb_extents, spine.bounds["obb/extents"])
    assert spine.length == pytest.approx(2.0) == spine.obb_extents[0]
    np.testing.assert_allclose(spine.rotation, smorph.rotation_matrix(spine.rotation_quaternion))
    np.testing.assert_allclose(spine.rotation_quaternion, spine.attachment["rotation_quaternion"])
    assert spine.path_distance_to_soma == pytest.approx(1.0) and spine.flatness == pytest.approx(1.2)
    # Every stored value of a spine is its row of the array of the spines with the plural name, read once.
    pairs = {name: member for name, member in vars(smorph.Spine).items() if isinstance(member, cached_property)}
    plural = {
        "rotation_quaternion": "rotation_quaternions",
        "flatness": "flatnesses",
        "path_distance_to_soma": "path_distances_to_soma",
        "euclidean_distance_to_soma": "euclidean_distances_to_soma",
        "aabb": "aabbs",
        "obb_center": "obb_centers",
    }  # the afferent_* datasets, obb_axes, obb_extents and obb_orientations keep their name
    assert len(pairs) == 19
    for name in pairs:
        array = getattr(spines, plural.get(name, name))
        for other in spines:
            np.testing.assert_array_equal(getattr(other, name), array[other.index], err_msg=name)
    np.testing.assert_array_equal(spines.types, spines.table["type"])
    np.testing.assert_array_equal(spines.valid, [s.valid for s in spines])
    np.testing.assert_array_equal(spines.invalidities, spines.table["invalidity"])
    np.testing.assert_array_equal(spines.mesh_indices, spines.table["mesh_index"])
    np.testing.assert_array_equal(spines.rotation_quaternions, spines.attachment["rotation_quaternion"])
    np.testing.assert_array_equal(spines.afferent_surface_z, spines.attachment["afferent_surface_z"])


# MorphIO ----------------------------------------------------------------------------------------------


def test_a_profile_morphology_as_a_morphio_morphology(neuron):
    m = neuron.spines[0].morphology.to_morphio()
    assert isinstance(m, morphio.mut.Morphology)
    (root,) = m.root_sections
    assert root.type == morphio.SectionType.spine_neck and len(root.points) == 2
    (head,) = root.children
    assert head.type == morphio.SectionType.spine_head and len(head.points) == 2
    np.testing.assert_allclose(root.points[0], [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(head.points[0], root.points[-1], atol=1e-6)  # the shared point
    np.testing.assert_allclose(head.diameters, [0.6, 0.6], atol=1e-6)


def test_a_skeleton_reference_frame_as_a_morphio_morphology(neuron):
    m = neuron.spines[2].skeleton_reference_frame.to_morphio()
    (root,) = m.root_sections
    assert root.type == morphio.SectionType.undefined and len(root.points) == 2


def test_the_frame_of_the_morphio_morphology(neuron):
    spine = neuron.spines[0]
    local = spine.morphology.to_morphio().root_sections[0].points[0]
    in_neuron = spine.morphology.to_morphio(frame="neuron").root_sections[0].points[0]
    np.testing.assert_allclose(local, [0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(in_neuron, [3.5, 2, 0.5], atol=1e-5)  # the origin of the frame: afferent_surface
    # A view that was not made by a spine does not know the frame of its spine.
    bare = neuron.spines.morphologies.get(0)
    with pytest.raises(ValueError, match="frame of its spine"):
        bare.to_morphio(frame="neuron")
    with pytest.raises(ValueError, match="Unknown frame"):
        spine.morphology.to_morphio(frame="world")


def test_all_the_spines_as_a_morphio_morphology(neuron):
    m = neuron.spines.to_morphio()
    assert len(m.root_sections) == 2  # spines 0 and 2: the spine without profiles has no root
    types = sorted(s.type for r in m.root_sections for s in [r, *r.children])
    assert types == sorted(
        [morphio.SectionType.spine_neck, morphio.SectionType.spine_head, morphio.SectionType.spine_head]
    )
    in_neuron = neuron.spines.to_morphio(frame="neuron")
    np.testing.assert_allclose(in_neuron.root_sections[1].points[0], [2.5, 6, 0.5], atol=1e-5)  # spine 2: its origin
    with pytest.raises(TypeError):
        # the spines are always read from their profile morphologies
        neuron.spines.to_morphio(source="skeleton_reference_frames")
    with pytest.raises(ValueError, match="Unknown frame"):
        neuron.spines.to_morphio(frame="world")


def test_an_index_must_be_an_integer(neuron):
    spines = neuron.spines
    assert spines[np.int64(1)].index == 1
    for bad in (1.5, 1.0, "1", None, True, (1,)):
        with pytest.raises(TypeError, match="integers or slices"):
            spines[bad]
    with pytest.raises(IndexError, match="Spine 3 is out of range"):
        spines[np.int64(3)]


def test_filter_rejects_an_unknown_type(neuron):
    spines = neuron.spines
    with pytest.raises(ValueError, match=r"Unknown spine type \[ 'mushrom' \].*mushroom"):
        spines.filter(type="mushrom")
    with pytest.raises(ValueError, match=r"Unknown spine type \[ 3 \]"):
        spines.filter(type=["mushroom", 3])
    # A type of the format that no spine has is a valid filter with no result.
    assert spines.filter(type="filopodium") == []
    assert "mushroom" in spines.type_names and "undefined" in spines.type_names


def test_get_returns_the_spine_or_none(neuron):
    spines = neuron.spines
    assert spines.get(0).index == 0 and spines.get(2).index == 2
    assert spines.get(np.int64(1)).index == 1
    for outside in (3, 99, -1, -3, np.int64(3)):
        assert spines.get(outside) is None
    for bad in (1.5, "1", None, True):
        with pytest.raises(TypeError, match="integers"):
            spines.get(bad)


def test_the_heads_and_the_necks_of_a_spine(neuron):
    mushroom, no_mesh, stubby = neuron.spines
    assert (mushroom.number_of_heads, mushroom.number_of_necks) == (1, 1)
    assert (stubby.number_of_heads, stubby.number_of_necks) == (1, 0)
    assert (no_mesh.number_of_heads, no_mesh.number_of_necks) == (0, 0)
    (head,), (neck,) = mushroom.head_faces(), mushroom.neck_faces()
    np.testing.assert_array_equal(head, mushroom.mesh.triangles[2:4])
    np.testing.assert_array_equal(neck, mushroom.mesh.triangles[0:2])
    with pytest.raises(ValueError, match="no neck in its mesh"):
        stubby.neck_faces()
    with pytest.raises(ValueError, match="has no mesh"):
        no_mesh.head_faces()


def test_the_triangles_of_one_region_are_shared_out_among_the_sections_nearest_to_them(neuron, monkeypatch):
    spine = neuron.spines[0]
    triangles = np.asarray(spine.head_faces()[0])
    centers = np.asarray(spine.mesh.vertices, dtype=np.float64)[triangles].mean(axis=1)

    class Section:
        def __init__(self, xyz):
            self.xyz = xyz

    near_first, near_second = centers[0], centers[-1]
    monkeypatch.setattr(
        type(spine),
        "_profile_sections_of",
        lambda self, region: [Section(near_first[None]), Section(near_second[None])],
    )
    first, second = spine.head_faces()
    assert len(first) + len(second) == len(triangles)
    np.testing.assert_array_equal(first[0], triangles[0])
    np.testing.assert_array_equal(second[-1], triangles[-1])
