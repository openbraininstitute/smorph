"""Writes small, valid .morph, .spines and .smorph files for the tests, following the format of the
files."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

STRING = h5py.string_dtype("utf-8")
RING = 16


def _circle(center: np.ndarray, radius: float, u: np.ndarray, v: np.ndarray, count: int = RING) -> np.ndarray:
    theta = np.linspace(0, 2 * np.pi, count, endpoint=False)[:, None]
    return center + radius * (np.cos(theta) * u + np.sin(theta) * v)


# The morphology: /morphology/<neuron> has the soma points and the arbors (points and structure, which have no soma
# row and no soma points), and /morphology/detail has the soma mesh and the details of the samples, which have the
# rows of the samples.
# Three sections, stored depth-first:
#   section 0: basal dendrite, a root, 4 samples, statuses 0 1 1 2
#   section 1: basal dendrite, child of the section 0, 3 samples
#   section 2: axon, a root, 2 samples
#: offset, type, parent of the sections.
SECTIONS = [(0, 3, -1), (4, 3, 0), (7, 2, -1)]
#: The first coordinate y of the samples of every section.
SECTION_Y = [2, 6, 9]
STATUS = [0, 1, 1, 2, 1, 1, 1, 0, 1]
#: The samples of the arbors.
N = len(STATUS)
#: The sections of the arbors.
M = len(SECTIONS)
#: The points of the soma: a contour around its center.
SOMA = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, -1, 0, 0]], dtype=np.float32)
#: The soma node of the skeleton (not in the .morph file): the center of the distances of the spines.
SOMA_CENTER = np.array([0.1, 0.2, 0.3])
#: The attributes (units, columns) of the datasets of /spines, by path.
SPINES_ATTRIBUTES = {
    "attachment/rotation_quaternion": {"columns": "x,y,z,w"},
    "attachment/afferent_segment_offset": {"units": "micrometers"},
    "attachment/afferent_center_x": {"units": "micrometers"},
    "attachment/afferent_center_y": {"units": "micrometers"},
    "attachment/afferent_center_z": {"units": "micrometers"},
    "attachment/afferent_surface_x": {"units": "micrometers"},
    "attachment/afferent_surface_y": {"units": "micrometers"},
    "attachment/afferent_surface_z": {"units": "micrometers"},
    "morphologies/points": {"units": "micrometers", "columns": "x,y,z,diameter"},
    "morphologies/structure": {"columns": "offset,type,parent"},
    "morphologies/diameters": {"units": "micrometers", "columns": "minimum,maximum,mean"},
    "morphologies/perimeters": {"units": "micrometers"},
    "morphologies/ellipses": {"columns": "semi_major,semi_minor,major_axis_x,major_axis_y,major_axis_z"},
    "morphologies/profiles": {"units": "micrometers"},
    "morphologies/path_distances_from_section_start": {"units": "micrometers"},
    "morphologies/path_distance_to_soma": {"units": "micrometers"},
    "morphologies/euclidean_distance_to_soma": {"units": "micrometers"},
    "skeleton_reference_frames/points": {"units": "micrometers", "columns": "x,y,z,diameter"},
    "skeleton_reference_frames/structure": {"columns": "offset,parent"},
    "meshes/vertices": {"units": "micrometers"},
    "meshes/structure": {"columns": "face_offset,region_type,parent"},
    "meshes/bounds/aabb": {"units": "micrometers", "columns": "xmin,ymin,zmin,xmax,ymax,zmax"},
    "meshes/bounds/obb/center": {"units": "micrometers"},
    "meshes/bounds/obb/extents": {"units": "micrometers"},
}
#: The attributes (units, columns) of the datasets of the morphology, by path under /morphology.
ARBORS_ATTRIBUTES = {
    "{neuron}/soma/points": {"units": "micrometers", "columns": "x,y,z,diameter"},
    "{neuron}/arbors/points": {"units": "micrometers", "columns": "x,y,z,diameter"},
    "{neuron}/arbors/structure": {"columns": "offset,type,parent"},
    "detail/arbors/diameters": {"units": "micrometers", "columns": "minimum,maximum,mean"},
    "detail/arbors/profiles": {"units": "micrometers"},
    "detail/arbors/ellipses": {
        "columns": (
            "semi_major,semi_minor,orientation,center_x,center_y,center_z,"
            "tangent_x,tangent_y,tangent_z,normal_x,normal_y,normal_z"
        )
    },
    "detail/arbors/perimeter": {"units": "micrometers"},
    "detail/arbors/path_distances_from_section_start": {"units": "micrometers"},
}


def _describe(root: h5py.Group, attributes: dict[str, dict[str, str]], neuron: str = "cell") -> None:
    """Sets the ``units`` and ``columns`` attributes that the format gives to a dataset."""
    for path, values in attributes.items():
        if path.replace("{neuron}", neuron) not in root:
            continue
        for key, value in values.items():
            root[path.replace("{neuron}", neuron)].attrs[key] = value


def _dataset(group: h5py.Group, name: str, data: np.ndarray, compress: bool) -> None:
    """A dataset, compressed (gzip with the shuffle filter, chunked) when asked."""
    if compress and data.size:
        group.create_dataset(name, data=data, compression="gzip", shuffle=True, chunks=True)
    else:
        group[name] = data


def write_morphology(
    group: h5py.Group,
    soma: bool = True,
    neuron: str = "cell",
    mesh: bool = True,
    soma_points: np.ndarray = SOMA,
    compress: bool = False,
) -> None:
    """``/morphology``: the soma (its points, and its mesh when ``mesh``) when ``soma``, and the arbors."""
    detail = group.create_group("detail")
    if soma and mesh:
        s = detail.create_group("soma")
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
        _dataset(s, "mesh/vertices", vertices, compress)
        _dataset(s, "mesh/triangles", triangles, compress)
    a = detail.create_group("arbors")
    a.create_group("loops")
    structure = np.array(SECTIONS, dtype=np.int64)
    points = np.zeros((N, 4), dtype=np.float32)
    distance = np.zeros(N, dtype=np.float32)
    stops = [*structure[1:, 0], N]
    for (start, _, _), stop, y in zip(structure, stops, SECTION_Y):
        count = stop - start
        points[start:stop, 0] = 2 + np.arange(count)
        points[start:stop, 1] = y
        points[start:stop, 3] = 2 * (0.25 + 0.05 * np.arange(count))  # the diameter of the node
        distance[start:stop] = np.arange(count)
    status = np.array(STATUS, dtype=np.uint8)
    radius = points[:, 3] / 2
    diameters = np.repeat(2 * radius[:, None], 3, axis=1).astype(np.float32)
    tangent, normal, binormal = np.eye(3)
    profiles = np.full((N, RING, 3), np.nan, dtype=np.float32)
    ellipses = np.full((N, 12), np.nan, dtype=np.float32)
    perimeter = np.full(N, np.nan, dtype=np.float32)
    for j in np.flatnonzero(status):
        center = points[j, :3]
        profiles[j] = _circle(center, radius[j], normal, binormal)
        ellipses[j] = [radius[j], radius[j], 0, *center, *tangent, *normal]
        perimeter[j] = 2 * np.pi * radius[j]
    morphology = group.create_group(neuron)  # named after the neuron
    if soma:
        _dataset(morphology.create_group("soma"), "points", np.asarray(soma_points, dtype=np.float32), compress)
    skeleton = morphology.create_group("arbors")
    _dataset(skeleton, "points", points, compress)
    _dataset(skeleton, "structure", structure, compress)
    a.attrs.update(smoothing_radius=np.int64(3))
    _dataset(a, "diameters", diameters, compress)
    _dataset(a, "profiles", profiles, compress)
    _dataset(a, "ellipses", ellipses, compress)
    _dataset(a, "profile_status", status, compress)
    _dataset(a, "perimeter", perimeter, compress)
    _dataset(a, "path_distances_from_section_start", distance, compress)
    _dataset(a, "section_branch", np.array([10, 11, 12], dtype=np.int64), compress)
    _describe(group, ARBORS_ATTRIBUTES, neuron)


# The spines (S = 3), in the layout of /spines:
#   0: mushroom, valid; a mesh of 5 vertices cut in a neck (2 triangles) and a head (2 triangles) on it; a
#      skeleton reference frame of 3 points in one section; a profile morphology of 4 points in two sections (a
#      neck, then the head on it); attached to the section 0 of the arbors (row 1 of structure), segment 1
#   1: slender, invalid (no mesh): not on the morphology, a placeholder everywhere
#   2: stubby, valid; a mesh of 4 vertices and 2 triangles in one head; a skeleton reference frame of 2 points; a
#      profile morphology of 2 points in one head section; attached to the section 1 of the arbors (row 2), segment 0
SPINE_TYPE_NAMES = ["undefined", "mushroom", "thin", "branched", "stubby", "filopodium", "slender", "complex"]
SPINE_TYPE_LETTERS = ["u", "m", "t", "b", "s", "f", "l", "x"]
INVALIDITY_NAMES = [
    "valid",
    "no_mesh",
    "degenerate_mesh",
    "base_cut_failed",
    "overlaps_neighbour",
    "no_profile",
    "invalid_skeleton",
    "invalid_placement",
    "other",
]
REGION_NAMES = ["undefined", "base", "neck", "head"]


def write_spines(group: h5py.Group) -> None:
    nan = np.nan
    group.attrs.update(number_spines=np.int64(3), frame="local", units="micrometers")
    properties = group.create_group("properties")
    properties["type"] = np.array([b"m", b"l", b"s"], dtype="S1")
    properties["type"].attrs.create("type_letters", SPINE_TYPE_LETTERS, dtype=STRING)
    properties["type"].attrs.create("type_names", SPINE_TYPE_NAMES, dtype=STRING)
    properties["invalidity"] = np.array([0, 1, 0], dtype=np.uint8)
    properties["invalidity"].attrs.create("invalidity_names", INVALIDITY_NAMES, dtype=STRING)

    attachment = group.create_group("attachment")
    # On the samples of the arbors: spine 0 is on the segment 1 of its section (from (3, 2, 0) to (4, 2, 0)), half
    # way along it; spine 2 on the segment 0 of its section (from (2, 6, 0) to (3, 6, 0)), half way along it.
    center = np.array([[3.5, 2, 0], [nan] * 3, [2.5, 6, 0]], dtype=np.float32)
    surface = np.array([[3.5, 2, 0.5], [1, 1, 1.5], [2.5, 6, 0.5]], dtype=np.float32)  # never NaN
    attachment["afferent_section_id"] = np.array([1, -1, 2], dtype=np.int32)
    attachment["afferent_section_pos"] = np.array([0.5, nan, 0.25], dtype=np.float32)
    attachment["afferent_segment_id"] = np.array([1, -1, 0], dtype=np.int32)
    attachment["afferent_segment_offset"] = np.array([0.5, nan, 0.5], dtype=np.float32)
    for k, axis in enumerate("xyz"):
        attachment[f"afferent_center_{axis}"] = center[:, k]
        attachment[f"afferent_surface_{axis}"] = surface[:, k]
    attachment["rotation_quaternion"] = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (3, 1))

    # The profile morphologies: a section is of one region; a point is a profile.
    morphologies = group.create_group("morphologies")
    # The head starts where the neck ends: that point is stored once in each section, with the region of its own.
    y = np.array([0.0, 0.2, 0.2, 0.6, nan, 0.0, 0.2])
    r = np.array([0.1, 0.1, 0.3, 0.3, nan, 0.25, 0.25])
    regions = np.array([2, 2, 3, 3, 0, 3, 3], dtype=np.uint8)  # the section of each point; 0: the placeholder
    zero = np.where(np.isnan(y), nan, 0.0)
    points = np.stack([zero, y, zero, 2 * r], axis=1).astype(np.float32)  # x, y, z, effective diameter
    x_axis, y_axis, z_axis = np.eye(3)
    morphologies["points"] = points
    morphologies["structure"] = np.array([[0, 2, -1], [2, 3, 0], [4, 0, -1], [5, 3, -1]], dtype=np.int32)
    morphologies["regions"] = regions
    morphologies["diameters"] = np.repeat(2 * r[:, None], 3, axis=1).astype(np.float32)
    morphologies["perimeters"] = (2 * np.pi * r).astype(np.float32)
    morphologies["tangents"] = np.where(np.isnan(y)[:, None], nan, np.tile(y_axis, (7, 1))).astype(np.float32)
    morphologies["ellipses"] = np.concatenate(
        [r[:, None], r[:, None], np.where(np.isnan(y)[:, None], nan, np.tile(x_axis, (7, 1)))], axis=1
    ).astype(np.float32)
    morphologies["profiles"] = np.stack([_circle(points[i, :3], r[i], x_axis, -z_axis) for i in range(7)]).astype(
        np.float32
    )
    morphologies["path_distances_from_section_start"] = np.array([0, 0.2, 0, 0.4, nan, 0, 0.2], dtype=np.float32)
    morphologies["flatnesses"] = np.array([1.2, nan, 1.1], dtype=np.float32)
    morphologies["path_distance_to_soma"] = np.array([1.0, nan, 4.0], dtype=np.float32)
    morphologies["euclidean_distance_to_soma"] = np.linalg.norm(surface - SOMA_CENTER, axis=1).astype(np.float32)
    for name in ("structure", "regions"):
        morphologies[name].attrs.create("region_names", REGION_NAMES, dtype=STRING)

    skeleton_reference_frames = group.create_group("skeleton_reference_frames")
    skeleton_reference_frames["points"] = np.array(
        [[0, 0, 0, 0.4], [0, 0.5, 0, 0.4], [0, 1, 0, 0.6], [nan] * 4, [0, 0, 0, 0.6], [0, 0.4, 0, 0.6]],
        dtype=np.float32,
    )
    skeleton_reference_frames["structure"] = np.array([[0, -1], [3, -1], [4, -1]], dtype=np.int32)

    meshes = group.create_group("meshes")
    v0 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 2, 0]], dtype=np.float32)
    t0 = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [0, 2, 4]], dtype=np.int32)
    v2 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    t2 = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
    meshes["vertices"] = np.concatenate([v0, v2])
    meshes["triangles"] = np.concatenate([t0, t2])
    meshes["vertex_offsets"] = np.array([0, 5, 5, 9], dtype=np.int64)
    meshes["triangle_offsets"] = np.array([0, 4, 4, 6], dtype=np.int64)
    # Spine 0: a neck (triangles 0 and 1) and the head on it (2 and 3); spine 1: one region of type 0; spine 2: a head.
    meshes["structure"] = np.array([[0, 2, -1], [2, 3, 0], [0, 0, -1], [0, 3, -1]], dtype=np.int32)
    meshes["structure"].attrs.create("region_names", REGION_NAMES, dtype=STRING)
    bounds = meshes.create_group("bounds")
    bounds["aabb"] = np.array([[0, 0, 0, 1, 2, 0], [nan] * 6, [0, 0, 0, 1, 1, 1]], dtype=np.float32)
    bounds["obb/center"] = np.array([[0.5, 1, 0], [nan] * 3, [0.5, 0.5, 0.5]], dtype=np.float32)
    axes = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float32)
    bounds["obb/axes"] = np.stack([axes, np.full((3, 3), nan), axes]).astype(np.float32)
    bounds["obb/orientations"] = bounds["obb/axes"][:]
    bounds["obb/extents"] = np.array([[2, 1, 0], [nan] * 3, [1, 1, 1]], dtype=np.float32)
    _describe(group, SPINES_ATTRIBUTES)


def _root(file: h5py.File, version: tuple[int, int], neuron: str) -> None:
    file.attrs["smorph_version"] = np.array(version, dtype=np.uint32)
    file.attrs["neuron"] = neuron


def write_morph_file(
    path: Path,
    neuron: str = "cell",
    soma: bool = True,
    version: tuple[int, int] = (1, 0),
    mesh: bool = True,
    soma_points: np.ndarray = SOMA,
    compress: bool = False,
) -> Path:
    with h5py.File(path, "w") as f:
        _root(f, version, neuron)
        write_morphology(
            f.create_group("morphology"),
            soma=soma,
            neuron=neuron,
            mesh=mesh,
            soma_points=soma_points,
            compress=compress,
        )
    return path


def write_spines_file(path: Path, neuron: str = "cell") -> Path:
    with h5py.File(path, "w") as f:
        _root(f, (1, 0), neuron)
        write_spines(f.create_group("spines"))
    return path


def write_smorph_file(path: Path, morph: Path | None, spines: Path | None, neuron: str = "cell") -> Path:
    """The container: the groups of the two parts, copied into one file."""
    with h5py.File(path, "w") as target:
        _root(target, (1, 0), neuron)
        for source_path, name in ((morph, "morphology"), (spines, "spines")):
            if source_path is None:
                continue
            with h5py.File(source_path, "r") as source:
                source.copy(source[name], target, name=name)
    return path
