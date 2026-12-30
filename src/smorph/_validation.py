"""The invariants of the formats, checked on a neuron.

Every invariant has an identifier, ``<group>.<name>``, and a definition (``smorph._validation.INVARIANTS``): an
:class:`Issue` names the invariant it breaks and carries its definition, so a failure is understood on its own.

:func:`validate` returns the failures; :func:`check` raises :class:`ValidationError` on the first
set of failures. The checks read every dataset they cover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._arbors import Arbors
from ._neuron import Neuron
from ._soma import Soma
from ._spines import _POINT_DATASETS, Spines, rotation_matrix
from .types import INVALIDITY_NAMES, SPINE_TYPE_LETTERS, ProfileStatus, Region, SectionType

#: The codes of the section types, of the profile status and of the regions of the spines.
_SECTION_CODES = [int(t) for t in SectionType]
_STATUS_CODES = [int(s) for s in ProfileStatus]
_REGION_CODES = [int(r) for r in Region]


def _listed(codes: list[int] | tuple[str, ...]) -> str:
    """``0, 1, 2 or 3``."""
    items = [str(c) for c in codes]
    return f"{', '.join(items[:-1])} or {items[-1]}"


# The float32 datasets are compared with these tolerances.
RTOL, ATOL = 1e-3, 1e-4

# The largest distance of a ring point to the plane of its profile, in micrometers.
RING_PLANE_TOLERANCE = 1e-3


#: Every invariant that :func:`validate` checks, by identifier: its definition.
INVARIANTS: dict[str, str] = {
    "soma.mesh": (
        "mesh/vertices is [V, 3], mesh/triangles is [T, 3] with T > 0, and every vertex index of a triangle is below V."
    ),
    "arbors.rows": (
        "diameters, profiles, ellipses, profile_status, perimeter and path_distances_from_section_start have D = N - c "
        "rows (N those of points, c the samples of the soma contour: the offset of section 1), section_branch has M "
        "(those of structure); diameters is [D, 3], profiles is [D, R, 3] and ellipses is [D, 12]."
    ),
    "arbors.sections": (
        "Row 0 of structure is the soma (offset 0, type 1, parent -1) and section_branch[0] is -1; the offsets never "
        "decrease and lie in [0, N]; every type is 0, 1, 2, 3 or 4, and only row 0 has the type 1; the parent of every "
        "other section is an earlier section (0 for a root); every section has the type of the root section of its "
        "arbor."
    ),
    "arbors.soma-contour": (
        "The soma (row 0 of structure) holds the soma contour, as the .h5 morphology: its samples have the diameter 0 "
        "(they have no row in the details, so there is no NaN for them)."
    ),
    "arbors.profiles": (
        "Every profile_status is 0, 1 or 2; a sample without a profile is NaN in profiles and ellipses, a sample with "
        "one has no NaN there."
    ),
    "arbors.diameters": (
        "diameters and path_distances_from_section_start have no NaN; the three diameters of a sample without a "
        "profile are equal, and equal to the diameter of points (the node diameter); the mean of a sample with a "
        "profile is not above its maximum (relative tolerance 1e-3, absolute 1e-4 µm)."
    ),
    "spines.rows": (
        "Every dataset of properties, attachment and meshes/bounds, and flatnesses, path_distance_to_soma and "
        "euclidean_distance_to_soma of morphologies, has S rows; every other dataset of morphologies has P rows. Every "
        "type is one of the letters u, m, t, b, s, f, l, x, and every invalidity code names a reason."
    ),
    "spines.trees": (
        "In morphologies, skeleton_reference_frames and meshes, structure has S root sections and a root first; every "
        "parent is -1 or an earlier section of the same spine; the offsets never decrease within a spine and lie "
        "within the data of the spine (the points, or its triangles). The data of the first spine of morphologies and "
        "skeleton_reference_frames starts at row 0, and the spines follow each other. The face offset of the root "
        "region of every spine is 0."
    ),
    "spines.regions": (
        "Every type of a section of morphologies, every region of a point and every type of a region of meshes is 0, "
        "1, 2 or 3; the region of every point of morphologies is the type of its section. A section of type 0 of "
        "morphologies is the only section of its spine and has one point, of NaN."
    ),
    "spines.diameters": (
        "No diameter is negative, and a measured profile has minimum ≤ mean ≤ maximum (to a relative tolerance of 1e-3 "
        "and an absolute tolerance of 1e-4 µm)."
    ),
    "spines.profiles": (
        "An ellipse has semi_major ≥ semi_minor, semi_major · semi_minor equal to the square of half the diameter of "
        "its point (to 1 %), and a unit major axis perpendicular to the tangent; every point of a profile is within "
        "1e-3 µm of the plane of its profile (through its point, normal to its tangent)."
    ),
    "spines.meshes": (
        "vertex_offsets and triangle_offsets are offsets ([S + 1], from 0, never decreasing, to the number of vertices "
        "and of triangles). Every vertex index of a triangle is below the number of vertices of its spine. A spine "
        "without a triangle has one region, of type 0."
    ),
    "spines.boxes": (
        "The axis-aligned box and the four datasets of the oriented box are NaN together; a box has its minimum below "
        "its maximum; the axes of an oriented box are orthonormal and right-handed, and obb/orientations is "
        "R(rotation_quaternion) · obb/axes."
    ),
    "spines.attachment": (
        "afferent_section_id and afferent_segment_id are -1 together; afferent_section_pos, afferent_segment_offset, "
        "afferent_center_x, afferent_center_y, afferent_center_z and path_distance_to_soma are NaN exactly for those "
        "spines; afferent_surface_x, afferent_surface_y and afferent_surface_z are never NaN. Otherwise "
        "afferent_section_id is a row of /morphology/<neuron>/structure (0, the soma, to the number of rows minus "
        "one), a spine being on any section or on the soma; for a section, afferent_segment_id is below the number of "
        "samples of the section minus one; afferent_section_pos is in [0, 1] and afferent_segment_offset is not "
        "negative."
    ),
}


@dataclass(frozen=True)
class Issue:
    """One failed invariant: the component (``soma``, ``arbors``, ``spines``), what failed, and the identifier of
    the invariant it breaks (a key of ``smorph._validation.INVARIANTS``)."""

    #: The component that failed (``soma``, ``arbors`` or ``spines``).
    component: str
    #: What failed.
    message: str
    #: The identifier of the invariant it breaks, ``<group>.<name>``; ``None`` without one.
    invariant: str | None = None

    @property
    def description(self) -> str | None:
        """The definition of the invariant (``smorph._validation.INVARIANTS``), ``None`` without one."""
        return None if self.invariant is None else INVARIANTS.get(self.invariant)

    def __str__(self) -> str:
        return f"[{self.invariant or self.component}] {self.message}"


class ValidationError(ValueError):
    """Raised by ``load(..., validate=True)`` when an invariant fails; ``issues`` lists every failure."""

    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("The neuron does not satisfy its format:\n" + "\n".join(f"  {i}" for i in issues))


class _Report:
    def __init__(self, component: str, issues: list[Issue]):
        self.component, self.issues = component, issues
        self.invariant: str | None = None

    def at(self, invariant: str) -> None:
        """The invariant that the next checks are about, named in their issues."""
        self.invariant = invariant

    def expect(self, condition: bool, message: str) -> bool:
        if not condition:
            self.issues.append(Issue(self.component, message, self.invariant))
        return bool(condition)


def _all_nan(values: np.ndarray) -> np.ndarray:
    return np.isnan(values.reshape(len(values), -1)).all(axis=1)


def _any_nan(values: np.ndarray) -> np.ndarray:
    return np.isnan(values.reshape(len(values), -1)).any(axis=1)


def _check_offsets(report: _Report, offsets: np.ndarray, number_spines: int, total: int, name: str) -> bool:
    if not report.expect(
        offsets.shape == (number_spines + 1,), f"{name} has the shape {offsets.shape}, not {(number_spines + 1,)}."
    ):
        return False
    ok = report.expect(int(offsets[0]) == 0, f"{name} does not start at 0.")
    ok &= report.expect(bool((np.diff(offsets) >= 0).all()), f"{name} decreases.")
    ok &= report.expect(int(offsets[-1]) == total, f"{name} ends at {int(offsets[-1])}, not at the total {total}.")
    return ok


# Soma -------------------------------------------------------------------------------------------------


def validate_soma(soma: Soma) -> list[Issue]:
    """The failed invariants of the soma: the shapes of the mesh and the indices of the triangles."""
    issues: list[Issue] = []
    report = _Report("soma", issues)
    report.at("soma.mesh")
    vertices, triangles = soma.vertices, soma.triangles
    report.expect(vertices.ndim == 2 and vertices.shape[1] == 3, f"mesh/vertices has the shape {vertices.shape}.")
    report.expect(triangles.ndim == 2 and triangles.shape[1] == 3, f"mesh/triangles has the shape {triangles.shape}.")
    report.expect(len(triangles) > 0, "The soma mesh has no triangles.")
    if len(triangles):
        report.expect(int(triangles.max()) < len(vertices), "A triangle of the soma refers to a missing vertex.")
    return issues


# Arbors -----------------------------------------------------------------------------------------------


def validate_arbors(arbors: Arbors) -> list[Issue]:
    """The failed invariants of the arbors: the rows of the datasets, the soma contour,
    the tree of the sections, their types, the profiles and the diameters."""
    issues: list[Issue] = []
    report = _Report("arbors", issues)
    report.at("arbors.rows")
    points, structure = arbors.points, arbors.structure
    n, m = len(points), len(structure)
    contour = arbors.number_soma_contour_samples if m else 0
    d = n - contour
    details = ("diameters", "profiles", "ellipses", "profile_status", "perimeter", "path_distances_from_section_start")
    # The details that a later stage can use: the right rows and the right shape.
    usable = {}
    for name in details:
        rows = len(getattr(arbors, name))
        usable[name] = report.expect(
            rows == d, f"{name} has {rows} rows, not {d} ({n} samples without the {contour} of the soma)."
        )
    usable["diameters"] &= report.expect(
        arbors.diameters.shape[1:] == (3,), f"diameters has the shape {arbors.diameters.shape}."
    )
    branch_usable = report.expect(
        len(arbors.section_branch) == m, f"section_branch has {len(arbors.section_branch)} rows, not {m}."
    )
    usable["profiles"] &= report.expect(
        arbors.profiles.ndim == 3 and arbors.profiles.shape[2] == 3,
        f"profiles has the shape {arbors.profiles.shape}, not [D, ring_points, 3].",
    )
    usable["ellipses"] &= report.expect(
        arbors.ellipses.shape[1:] == (12,), f"ellipses has the shape {arbors.ellipses.shape}."
    )
    if m == 0:
        return issues

    # Sections: they need ``structure`` (and ``section_branch`` for its soma row).
    report.at("arbors.sections")
    before_sections = len(issues)
    offsets, types, parents = structure[:, 0], structure[:, 1], structure[:, 2]
    report.expect(
        structure[0].tolist()[0:3:2] == [0, -1] and types[0] == 1,
        f"Section 0 is not the soma (offset 0, type 1, parent -1): {structure[0].tolist()}.",
    )
    report.expect(bool((np.diff(offsets) >= 0).all()), "The section offsets decrease.")
    report.expect(bool(((offsets >= 0) & (offsets <= n)).all()), "A section offset is outside the samples.")
    report.expect(bool(np.isin(types, _SECTION_CODES).all()), f"A section type is not {_listed(_SECTION_CODES)}.")
    rest = np.arange(1, m)
    report.expect(
        bool(((parents[1:] >= 0) & (parents[1:] < rest)).all()),
        "A section has a parent that is not an earlier section.",
    )
    if branch_usable:
        report.expect(arbors.section_branch[0] == -1, "The soma section has a skeleton branch.")
    report.expect(not bool((types[1:] == 1).any()), "A section other than row 0 has the soma type (1).")
    # Every section has the type of its arbor (its root section), so that counting the sections of a
    # type and the sections of the arbors of that type give the same answer.
    if len(issues) == before_sections:
        root_types = np.array(types)
        for row in range(1, len(parents)):  # a parent is an earlier section
            if parents[row] > 0:
                root_types[row] = root_types[parents[row]]
        mixed = np.flatnonzero(types[1:] != root_types[1:]) + 1
        report.expect(
            not len(mixed),
            f"{len(mixed)} sections do not have the type of their arbor "
            f"(the first: section {mixed[0] if len(mixed) else -1}).",
        )
    # The soma contour: ``points`` only.
    report.at("arbors.soma-contour")
    report.expect(bool((arbors.points[:contour, 3] == 0).all()), "A point of the soma contour has a diameter.")

    # Profiles: they need ``profile_status`` and the datasets that it describes.
    status = arbors.profile_status
    none = status == ProfileStatus.NO_PROFILE
    report.at("arbors.profiles")
    if usable["profile_status"]:
        report.expect(bool(np.isin(status, _STATUS_CODES).all()), f"A profile_status is not {_listed(_STATUS_CODES)}.")
        for name in ("profiles", "ellipses"):
            if usable[name]:
                values = getattr(arbors, name)
                report.expect(bool(_all_nan(values[none]).all()), f"A sample without a profile has values in {name}.")
                report.expect(not bool(_any_nan(values[~none]).any()), f"A sample with a profile has NaN in {name}.")

    # Diameters: they need ``diameters``, and ``profile_status`` for the samples without a profile.
    report.at("arbors.diameters")
    diameters = arbors.diameters
    if usable["diameters"]:
        path_distances = arbors.path_distances_from_section_start
        nan = np.isnan(diameters).any() or (
            usable["path_distances_from_section_start"] and np.isnan(path_distances).any()
        )
        report.expect(not bool(nan), "The diameters or the path distances have NaN (the soma contour has no row).")
    if usable["diameters"] and usable["profile_status"]:
        report.expect(
            bool(np.allclose(diameters[none], diameters[none, :1], rtol=RTOL, atol=ATOL)),
            "A sample without a profile has diameters that are not its node diameter.",
        )
        report.expect(
            bool(np.allclose(diameters[none, 0], arbors.points[contour:, 3][none], rtol=RTOL, atol=ATOL)),
            "A sample without a profile has a diameter in points that is not its node diameter.",
        )
        report.expect(
            bool((diameters[~none, 2] <= diameters[~none, 1] * (1 + RTOL) + ATOL).all()),
            "A sample with a profile has a mean diameter above its maximum.",
        )
    return issues


# Spines -----------------------------------------------------------------------------------------------


def validate_spines(spines: Spines, arbors: Arbors | None = None) -> list[Issue]:
    """The failed invariants of the spines.

    One failure does not hide another: every stage runs, and a stage is skipped only when a dataset that it
    reads is unusable, because it does not have the rows or the shape that the stage indexes: the per-spine
    datasets of ``spines.boxes`` and ``spines.attachment`` (checked by ``spines.rows``), the point datasets that
    ``spines.regions``, ``spines.diameters`` and ``spines.profiles`` read (checked by ``spines.rows``) and the trees
    that they walk (checked by ``spines.trees``).

    ``spines.attachment`` also checks the spines against the sections of the arbors, when they are given.
    """
    issues: list[Issue] = []
    report = _Report("spines", issues)
    usable = _spine_rows(report, spines)
    trees = _spine_trees(report, spines)
    _spine_meshes(report, spines, trees)
    if {"meshes/bounds", "properties"} <= usable:
        _spine_boxes(report, spines)
    if {"attachment", "morphologies/spine"} <= usable:
        _spine_attachment(report, spines, arbors)
    if "morphologies" in trees and "morphologies/points" in usable:
        _spine_morphologies(report, spines)
    return issues


def _spine_rows(report: _Report, spines: Spines) -> set[str]:
    """``spines.rows``: one row per spine, one row per point. Returns the groups whose datasets have the rows."""
    report.at("spines.rows")
    s = len(spines)
    usable: set[str] = set()
    for group, columns in (
        ("properties", spines._properties),
        ("attachment", spines._attachment),
        ("meshes/bounds", spines.meshes.bounds),
    ):
        usable.add(group)
        for name, column in columns.items():
            if not report.expect(len(column) == s, f"{group}/{name} has {len(column)} rows, not number_spines = {s}."):
                usable.discard(group)
    morphologies = spines.morphologies
    usable.add("morphologies/spine")
    for name, column in (
        ("flatnesses", spines.flatnesses),
        ("path_distance_to_soma", spines.path_distances_to_soma),
        ("euclidean_distance_to_soma", spines.euclidean_distances_to_soma),
    ):
        if not report.expect(len(column) == s, f"morphologies/{name} has {len(column)} rows, not number_spines = {s}."):
            usable.discard("morphologies/spine")
    points = len(morphologies.points)
    usable.add("morphologies/points")
    for name in _POINT_DATASETS:
        rows = len(morphologies.point_dataset(name))
        if not report.expect(rows == points, f"morphologies/{name} has {rows} rows, not {points} (those of points)."):
            usable.discard("morphologies/points")
    table = spines._table
    for name in ("type", "invalidity"):
        report.expect(len(table[name]) == s, f"properties/{name} has {len(table[name])} rows, not {s}.")
    report.expect(
        bool(np.isin(table["type_letter"], SPINE_TYPE_LETTERS).all()),
        f"A properties/type is not one of the letters {', '.join(SPINE_TYPE_LETTERS)}.",
    )
    report.expect(
        bool((table["invalidity_code"] < len(INVALIDITY_NAMES)).all()),
        "A properties/invalidity is not a known code.",
    )
    return usable


def _check_spine_tree(
    report: _Report,
    structure: np.ndarray,
    columns: int,
    number_spines: int,
    name: str,
    limits: np.ndarray | None,
    local: bool,
) -> bool:
    """The forest of a ``structure``: ``S`` roots and a root first, every parent -1 or an earlier section of the
    same spine, the offsets within the data of their spine, and the data of the first spine starting at row 0.

    ``limits`` is the number of rows of data of every spine, ``None`` when it is not known (a tree of points: the
    offsets are rows of the points, and ``limits[0]`` is then their total); ``local`` says that the offsets count
    from the first row of their spine (the face offsets of the meshes), and not from the start of the data.
    """
    if not report.expect(
        structure.ndim == 2 and structure.shape[1] == columns,
        f"{name}/structure has the shape {structure.shape}, not [L, {columns}].",
    ):
        return False
    parents = structure[:, columns - 1].astype(np.int64)
    offsets = structure[:, 0].astype(np.int64)
    roots = np.flatnonzero(parents < 0)
    ok = report.expect(
        len(roots) == number_spines, f"{name}: {len(roots)} root sections, not number_spines = {number_spines}."
    )
    ok &= report.expect(len(structure) > 0 and parents[0] == -1, f"{name}: the first section is not a root.")
    ok &= report.expect(bool((parents >= -1).all()), f"{name}: a parent is below -1.")
    if not ok:
        return False
    spine_of_section = np.cumsum(parents < 0) - 1
    inside = parents >= roots[spine_of_section]
    earlier = parents < np.arange(len(structure))
    ok &= report.expect(
        bool(((parents < 0) | (inside & earlier)).all()),
        f"{name}: a section has a parent that is not an earlier section of its spine.",
    )
    within_spine = np.diff(spine_of_section) == 0
    ok &= report.expect(
        bool((np.diff(offsets)[within_spine] >= 0).all()), f"{name}: the offsets of the sections of a spine decrease."
    )
    if local:
        ok &= report.expect(bool((offsets[roots] == 0).all()), f"{name}: the face offset of a root region is not 0.")
        if limits is not None:
            ok &= report.expect(
                bool(((offsets >= 0) & (offsets <= limits[spine_of_section])).all()),
                f"{name}: an offset is outside the triangles of its spine.",
            )
    else:
        # The first spine starts at the first row, and the spines follow each other: a row before the first root, or a
        # spine that starts before the one ahead of it, belongs to no spine.
        ok &= report.expect(
            int(offsets[roots[0]]) == 0,
            f"{name}: the first root section does not start at row 0 ({offsets[roots[0]]}).",
        )
        ok &= report.expect(
            bool((np.diff(offsets[roots]) >= 0).all()),
            f"{name}: the root sections do not start in the order of the spines.",
        )
        total = int(limits[0]) if limits is not None else 0
        ok &= report.expect(
            bool(((offsets >= 0) & (offsets < max(total, 1))).all()), f"{name}: an offset is outside the points."
        )
    return ok


def _spine_trees(report: _Report, spines: Spines) -> set[str]:
    """``spines.trees``: the three forests. Returns the names of those that hold."""
    report.at("spines.trees")
    s = len(spines)
    found: set[str] = set()
    morphologies, frames, meshes = spines.morphologies, spines.skeleton_reference_frames, spines.meshes
    points = np.array([len(morphologies.points)])
    if _check_spine_tree(report, morphologies.structure, 3, s, "morphologies", points, local=False):
        found.add("morphologies")
    points = np.array([len(frames.points)])
    if _check_spine_tree(report, frames.structure, 2, s, "skeleton_reference_frames", points, local=False):
        found.add("skeleton_reference_frames")
    counts = np.diff(meshes.triangle_offsets) if meshes.triangle_offsets.shape == (s + 1,) else None
    if _check_spine_tree(report, meshes.structure, 3, s, "meshes", counts, local=True):
        found.add("meshes")
    return found


def _spine_meshes(report: _Report, spines: Spines, trees: set[str]) -> None:
    """``spines.meshes``: the offsets, the triangles, and the single region of a spine without a triangle."""
    report.at("spines.meshes")
    s = len(spines)
    meshes = spines.meshes
    vertices, triangles = meshes.vertices, meshes.triangles
    ok = _check_offsets(report, meshes.vertex_offsets, s, len(vertices), "meshes/vertex_offsets")
    ok &= _check_offsets(report, meshes.triangle_offsets, s, len(triangles), "meshes/triangle_offsets")
    if not ok:
        return  # the counts of the vertices and triangles of a spine come from the offsets
    vertex_counts, triangle_counts = np.diff(meshes.vertex_offsets), np.diff(meshes.triangle_offsets)
    if len(triangles):
        spine_of_triangle = np.repeat(np.arange(s), triangle_counts)
        limit = vertex_counts[spine_of_triangle][:, None]
        report.expect(
            bool(((triangles >= 0) & (triangles < limit)).all()), "A triangle refers to a vertex outside its spine."
        )
    if "meshes" in trees:
        regions = np.diff(meshes.region_offsets)
        empty = triangle_counts == 0
        report.expect(bool((regions[empty] == 1).all()), "A spine without a triangle has not one region.")
        roots = meshes.roots[empty]
        report.expect(
            bool((meshes.structure[roots, 1] == Region.UNDEFINED).all()),
            "The region of a spine without a triangle is not of type 0.",
        )


def _spine_regions(report: _Report, spines: Spines) -> None:
    """``spines.regions`` of the profile morphologies, and of the regions of the meshes."""
    report.at("spines.regions")
    morphologies = spines.morphologies
    structure, regions, points = morphologies.structure, morphologies.regions, morphologies.points
    types = structure[:, 1]
    report.expect(
        bool(np.isin(types, _REGION_CODES).all()),
        f"A type of a section of morphologies is not {_listed(_REGION_CODES)}.",
    )
    report.expect(
        bool(np.isin(regions, _REGION_CODES).all()),
        f"A region of morphologies/regions is not {_listed(_REGION_CODES)}.",
    )
    starts = structure[:, 0].astype(np.int64)
    stops = np.concatenate((starts[1:], len(regions)), axis=None, dtype=np.int64)
    counts = np.maximum(stops - starts, 0)
    section_of_point = np.repeat(np.arange(len(structure)), counts)
    if len(section_of_point) == len(regions):
        report.expect(
            bool((regions == types[section_of_point]).all()), "The region of a point is not the type of its section."
        )
    # A section of type 0 is the only section of its spine, and has one point, of NaN.
    placeholder = types == Region.UNDEFINED
    sections_of_spine = np.diff(morphologies.section_offsets)
    spine_of_section = np.cumsum(structure[:, 2] < 0) - 1
    report.expect(
        bool((sections_of_spine[spine_of_section[placeholder]] == 1).all()),
        "A section of type 0 of morphologies is not the only section of its spine.",
    )
    report.expect(bool((counts[placeholder] == 1).all()), "A section of type 0 of morphologies has not one point.")
    if placeholder.any() and bool((counts[placeholder] == 1).all()):
        report.expect(
            bool(_all_nan(points[starts[placeholder], :3]).all()), "The point of a section of type 0 is not NaN."
        )
    report.expect(
        bool(np.isin(spines.meshes.structure[:, 1], _REGION_CODES).all()),
        f"A type of a region of meshes is not {_listed(_REGION_CODES)}.",
    )


def _spine_boxes(report: _Report, spines: Spines) -> None:
    """``spines.boxes``: the boxes of the meshes."""
    report.at("spines.boxes")
    bounds = spines.meshes.bounds
    aabb, axes, orientations = bounds["aabb"], bounds["obb/axes"], bounds["obb/orientations"]
    defined = ~_any_nan(aabb)
    together = [~_any_nan(bounds[name]) for name in ("obb/center", "obb/axes", "obb/orientations", "obb/extents")]
    report.expect(all(bool((d == defined).all()) for d in together), "The boxes of a spine are not NaN together.")
    report.expect(
        bool((aabb[defined, :3] <= aabb[defined, 3:] + ATOL).all()), "An AABB has a minimum above its maximum."
    )
    if defined.any():
        gram = np.einsum("sij,skj->sik", axes[defined], axes[defined])
        report.expect(bool(np.allclose(gram, np.eye(3), atol=1e-3)), "The axes of an OBB are not orthonormal.")
        report.expect(
            bool(np.allclose(np.linalg.det(axes[defined]), 1, atol=1e-3)), "The axes of an OBB are not right-handed."
        )
        rotations = np.stack([rotation_matrix(q) for q in spines.rotation_quaternions[defined]])
        report.expect(
            bool(np.allclose(np.einsum("sij,skj->ski", rotations, axes[defined]), orientations[defined], atol=1e-3)),
            "obb/orientations are not the axes in the neuron frame.",
        )


def _spine_attachment(report: _Report, spines: Spines, arbors: Arbors | None) -> None:
    """``spines.attachment``: where the spines are attached to the morphology, and, with the arbors, whether the
    section and the segment exist."""
    report.at("spines.attachment")
    section, segment = spines.afferent_section_id.astype(np.int64), spines.afferent_segment_id.astype(np.int64)
    report.expect(bool((section >= -1).all() and (segment >= -1).all()), "An afferent id is below -1.")
    off = section == -1
    report.expect(
        bool(((segment == -1) == off).all()), "afferent_section_id and afferent_segment_id are not -1 together."
    )
    for name in (
        "afferent_section_pos",
        "afferent_segment_offset",
        "afferent_center_x",
        "afferent_center_y",
        "afferent_center_z",
    ):
        report.expect(
            bool((np.isnan(getattr(spines, name)) == off).all()),
            f"{name} is not NaN exactly for the spines that are not on the morphology.",
        )
    report.expect(
        bool((np.isnan(spines.path_distances_to_soma) == off).all()),
        "path_distance_to_soma is not NaN exactly for the spines that are not on the morphology.",
    )
    for name in ("afferent_surface_x", "afferent_surface_y", "afferent_surface_z"):
        report.expect(not bool(np.isnan(getattr(spines, name)).any()), f"{name} is NaN.")
    on = ~off
    if not on.any():
        return
    position, offset = spines.afferent_section_pos[on], spines.afferent_segment_offset[on]
    report.expect(bool(((position >= 0) & (position <= 1)).all()), "afferent_section_pos is not in [0, 1].")
    report.expect(bool((offset >= 0).all()), "afferent_segment_offset is negative.")
    if arbors is None:
        return
    # A spine may be on any section (a dendrite, the axon) or on the soma, which is the row 0 of structure and has no
    # segment to check.
    exists = section[on] < arbors.number_section_rows
    report.expect(bool(exists.all()), "afferent_section_id is not a row of structure of the morphology.")
    if not exists.all():
        return
    on_section = section[on] >= 1
    ranges = [arbors.section_range(int(n) - 1) for n in section[on][on_section]]  # the number: the row minus the soma
    samples = np.array([stop - start for start, stop in ranges])
    report.expect(
        bool((segment[on][on_section] < samples - 1).all()),
        "afferent_segment_id is not below the number of samples of its section minus one.",
    )


def _spine_morphologies(report: _Report, spines: Spines) -> None:
    """``spines.regions``, ``spines.diameters`` and ``spines.profiles`` of the profile morphologies."""
    morphology = spines.morphologies
    points = morphology.points
    _spine_regions(report, spines)
    report.at("spines.diameters")
    diameters = morphology.diameters
    report.expect(
        not bool((diameters < 0).any() or (points[:, 3] < 0).any()),
        "A diameter is negative (a diameter that was not measured is NaN).",
    )
    measured = np.isfinite(diameters).all(axis=1)
    report.expect(
        bool(
            (diameters[measured, 0] <= diameters[measured, 2] * (1 + RTOL) + ATOL).all()
            and (diameters[measured, 2] <= diameters[measured, 1] * (1 + RTOL) + ATOL).all()
        ),
        "A profile has not minimum <= mean <= maximum.",
    )
    report.at("spines.profiles")
    ellipse, tangent = morphology.ellipses, morphology.tangents
    ok = ~_any_nan(ellipse)
    semi_major, semi_minor, major = ellipse[ok, 0], ellipse[ok, 1], ellipse[ok, 2:5]
    report.expect(bool((semi_major >= semi_minor * (1 - RTOL) - ATOL).all()), "An ellipse has semi_major < semi_minor.")
    report.expect(
        bool(np.allclose(semi_major * semi_minor, (points[ok, 3] / 2) ** 2, rtol=1e-2, atol=ATOL)),
        "An ellipse has semi_major * semi_minor != (diameter / 2)^2.",
    )
    report.expect(
        bool(np.allclose(np.linalg.norm(major, axis=1), 1, atol=1e-3)),
        "The major axis of an ellipse is not a unit vector.",
    )
    report.expect(
        bool(np.allclose(np.einsum("ij,ij->i", major, tangent[ok]), 0, atol=1e-3)),
        "The major axis of an ellipse is not perpendicular to its tangent.",
    )
    rings = morphology.profiles
    with_ring = ~_any_nan(rings)
    offset = rings[with_ring] - points[with_ring, None, :3]
    planar = np.abs(np.einsum("ikj,ij->ik", offset, tangent[with_ring]))
    report.expect(bool((planar < RING_PLANE_TOLERANCE).all()), "A profile point is out of the plane of its profile.")


# Neuron -----------------------------------------------------------------------------------------------


def validate(neuron: Neuron) -> list[Issue]:
    """Every invariant of the components of the neuron; an empty list when they all hold."""
    issues: list[Issue] = []
    if neuron.soma is not None:
        issues += validate_soma(neuron.soma)
    if neuron.arbors is not None:
        issues += validate_arbors(neuron.arbors)
    if neuron.spines is not None:
        issues += validate_spines(neuron.spines, neuron.arbors)
    return issues


def check(neuron: Neuron) -> None:
    """Raises :class:`ValidationError` when an invariant fails."""
    issues = validate(neuron)
    if issues:
        raise ValidationError(issues)
