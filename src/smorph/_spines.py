"""The spines: ``/spines``.

Row ``s`` of every per-spine dataset is the spine ``s``: the index of a spine is its row. The profile
morphologies, the skeleton reference frames and the meshes are stored for all the spines together, and are trees
without offsets per spine: root section ``s`` (the ``s``-th section with parent ``-1``) is spine ``s``, and a spine
without data has a single placeholder section. The meshes have the offsets ``vertex_offsets`` and
``triangle_offsets`` of ``S + 1`` rows, and are cut into anatomical regions by the order of their triangles
(``meshes/structure``).

The profile morphologies, the skeleton reference frames and the meshes are in the **local frame of their spine**
(origin at the point of the surface of the dendrite where the spine starts, ``afferent_surface``, and Y axis along the
spine):
``p_neuron = R(rotation_quaternion) · p_local + afferent_surface``, both from ``attachment``, which is in the neuron
frame. The direction and the orientation of a spine are not stored: they follow from its profile morphology.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from ._group import Group, freeze
from ._morphio import require_morphio

if TYPE_CHECKING:
    import morphio.mut

#: The spine types, by their code, and their letters in ``/spines/properties/type``.
SPINE_TYPES = ("undefined", "mushroom", "thin", "branched", "stubby", "filopodium", "slender", "complex")
SPINE_TYPE_LETTERS = ("u", "m", "t", "b", "s", "f", "l", "x")

#: The reasons of invalidity, by their code in ``/spines/properties/invalidity``.
INVALIDITY_NAMES = (
    "valid",
    "no_mesh",
    "degenerate_mesh",
    "base_cut_failed",
    "overlaps_neighbour",
    "no_profile",
    "invalid_skeleton",
    "invalid_placement",
    "other",
)

#: The anatomical regions of a spine, shared by the sections and the points of ``/spines/morphologies`` and by the
#: regions of ``/spines/meshes``.
UNDEFINED, BASE, NECK, HEAD = 0, 1, 2, 3

#: The names of the regions, by their code.
REGION_NAMES = ("undefined", "base", "neck", "head")

#: The name of the type of a MorphIO section for each region (``morphio.SectionType``): MorphIO has the types of the
#: parts of a spine. A section of a skeleton reference frame has no region: it is ``undefined``.
_MORPHIO_REGION_TYPES = {UNDEFINED: "undefined", BASE: "spine", NECK: "spine_neck", HEAD: "spine_head"}


def rotation_matrix(quaternion: np.ndarray) -> np.ndarray:
    """The rotation matrix ``[3, 3]`` of a unit quaternion ``x, y, z, w``."""
    x, y, z, w = (float(v) for v in quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _read_all(group: Group) -> dict[str, np.ndarray]:
    """Every dataset of a group and of its subgroups, by path."""
    arrays: dict[str, np.ndarray] = {}
    for name in group.keys():  # noqa: SIM118 (a Group is not a dict)
        if group.is_group(name):
            arrays.update({f"{name}/{key}": value for key, value in _read_all(group.child(name)).items()})
        else:
            arrays[name] = group.read(name)
    return arrays


def _check_frame(frame: str) -> None:
    if frame not in ("local", "neuron"):
        raise ValueError(f'Unknown frame [ {frame!r} ]: use "local" (the frame of the spine) or "neuron".')


def _append_tree(
    morphology: morphio.mut.Morphology,
    xyz: np.ndarray,
    diameter: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    parents: np.ndarray,
    types: np.ndarray,
) -> None:
    """Appends one tree (one spine) to a MorphIO morphology: a root section and its descendants. ``parents`` are
    local to the tree (-1 for the root); ``types`` are the regions of the sections (0 for ``undefined``)."""
    import morphio

    built: list[morphio.mut.Section] = []
    for i in range(len(starts)):
        level = morphio.PointLevel(xyz[starts[i] : stops[i]], diameter[starts[i] : stops[i]])
        kind = getattr(morphio.SectionType, _MORPHIO_REGION_TYPES.get(int(types[i]), "undefined"))
        if parents[i] < 0:
            built.append(morphology.append_root_section(level, kind))
        else:
            built.append(built[int(parents[i])].append_section(level, kind))


# Meshes ---------------------------------------------------------------------------------------------


class MeshRegion:
    """One anatomical region of the mesh of a spine: a run of its triangles, with a type and a parent region.

    A branched spine has one region per neck and per head, and the parent of a head is the neck it is on.
    """

    def __init__(self, mesh: SpineMesh, index: int):
        self._mesh = mesh
        #: The row of the region among the regions of the spine.
        self.index = index
        #: The type of the region (0 undefined, 1 base, 2 neck, 3 head).
        self.type = int(mesh.structure[index, 1])
        #: The parent region, local to the spine; -1 for a root.
        self.parent = int(mesh.structure[index, 2])

    def __repr__(self) -> str:
        return (
            f"MeshRegion({self.index}, type={self.type_name}, parent={self.parent}, triangles={self.number_triangles})"
        )

    @property
    def type_name(self) -> str:
        """The name of the type (``undefined``, ``base``, ``neck`` or ``head``)."""
        names = self._mesh.region_names
        return names[self.type] if 0 <= self.type < len(names) else f"type_{self.type}"

    @property
    def parent_region(self) -> MeshRegion | None:
        """The parent region, ``None`` for a root."""
        return None if self.parent < 0 else MeshRegion(self._mesh, self.parent)

    @property
    def children(self) -> list[MeshRegion]:
        """The regions that are on this one (the heads on a neck)."""
        return [MeshRegion(self._mesh, int(i)) for i in np.flatnonzero(self._mesh.structure[:, 2] == self.index)]

    @property
    def is_root(self) -> bool:
        """Whether the region has no parent."""
        return self.parent < 0

    @property
    def face_range(self) -> tuple[int, int]:
        """``(start, stop)``: the triangles of the region, among the triangles of the spine."""
        return int(self._mesh._face_offsets[self.index]), int(self._mesh._face_offsets[self.index + 1])

    @property
    def triangles(self) -> np.ndarray:
        """``[n, 3]``: the triangles of the region, with the vertex indices of the spine."""
        start, stop = self.face_range
        return self._mesh.triangles[start:stop]

    @property
    def number_triangles(self) -> int:
        """The number of triangles of the region."""
        start, stop = self.face_range
        return stop - start


class SpineMesh:
    """The mesh of one spine. Triangle indices are local to the spine (0 is its first vertex).

    The mesh is cut into regions by the order of its triangles: :attr:`regions` are runs of triangles that share
    the vertices of the spine.
    """

    def __init__(
        self,
        spine: int,
        vertices: np.ndarray,
        triangles: np.ndarray,
        structure: np.ndarray,
        region_names: Sequence[str] = REGION_NAMES,
    ):
        self.spine = spine
        self.vertices = vertices
        self.triangles = triangles
        #: int32 ``[Q, 3]``: ``face_offset, region_type, parent`` of every region of the spine, with the parents
        #: local to the spine (-1 for a root) and the offsets local to its triangles.
        self.structure = structure
        #: The names of the types of the regions, by their code.
        self.region_names = tuple(region_names)
        self._face_offsets = np.append(structure[:, 0], len(triangles)).astype(np.int64)

    def __repr__(self) -> str:
        return (
            f"SpineMesh(spine={self.spine}, vertices={len(self.vertices)}, triangles={len(self.triangles)}, "
            f"regions={len(self.structure)})"
        )

    @property
    def number_vertices(self) -> int:
        """The number of vertices of the mesh of the spine."""
        return len(self.vertices)

    @property
    def number_triangles(self) -> int:
        """The number of triangles of the mesh of the spine."""
        return len(self.triangles)

    @property
    def regions(self) -> list[MeshRegion]:
        """The regions of the mesh, in the order of the triangles."""
        return [MeshRegion(self, i) for i in range(len(self.structure))]

    def region(self, index: int) -> MeshRegion:
        """The region at a row of ``structure``.

        Raises:
            IndexError: The spine has no such region.
        """
        count = len(self.structure)
        if not -count <= index < count:
            raise IndexError(f"Region {index} is out of range ({count} regions).")
        return MeshRegion(self, int(index) % count)

    def regions_of(self, region_type: int | str) -> list[MeshRegion]:
        """The regions of a type, given by its code (``NECK``) or its name (``"neck"``); a branched spine has
        several necks and heads.

        Raises:
            ValueError: The name is not that of a region type.
        """
        if isinstance(region_type, str):
            if region_type not in self.region_names:
                raise ValueError(f"Unknown region [ {region_type!r} ]; the regions are {list(self.region_names)}.")
            region_type = self.region_names.index(region_type)
        return [MeshRegion(self, int(i)) for i in np.flatnonzero(self.structure[:, 1] == region_type)]

    @property
    def triangle_regions(self) -> np.ndarray:
        """int64 ``[T]``: the type of the region of every triangle (0 undefined, 1 base, 2 neck, 3 head), an index
        into :attr:`region_names`."""
        return np.repeat(self.structure[:, 1].astype(np.int64), np.diff(self._face_offsets))


class SpineMeshes:
    """``/spines/meshes``: the meshes of all the spines, their regions and their boxes."""

    def __init__(self, group: Group):
        self._group = group

    @property
    def attributes(self) -> dict[str, Any]:
        """The attributes of ``/spines/meshes``."""
        return self._group.attributes()

    def dataset_attributes(self, name: str) -> dict[str, Any]:
        """The attributes of one dataset of ``/spines/meshes``."""
        return self._group.attributes(name)

    @property
    def vertices(self) -> np.ndarray:
        """float32 ``[V, 3]``: all the vertices, each in the local frame of its spine."""
        return self._group.read("vertices")

    @property
    def triangles(self) -> np.ndarray:
        """int32 ``[T, 3]``: all the triangles, with indices local to their spine."""
        return self._group.read("triangles")

    @property
    def vertex_offsets(self) -> np.ndarray:
        """int64 ``[S + 1]``: the first vertex of every spine."""
        return self._group.read("vertex_offsets")

    @property
    def triangle_offsets(self) -> np.ndarray:
        """int64 ``[S + 1]``: the first triangle of every spine."""
        return self._group.read("triangle_offsets")

    @property
    def structure(self) -> np.ndarray:
        """int32 ``[Q, 3]``: ``face_offset, region_type, parent`` of every region, as stored: the offsets local to
        their spine, the parents global rows (-1 for a root)."""
        return self._group.read("structure")

    @cached_property
    def roots(self) -> np.ndarray:
        """The first region of every spine (the rows of ``structure`` without a parent)."""
        return freeze(np.flatnonzero(self.structure[:, 2] < 0))

    @cached_property
    def region_offsets(self) -> np.ndarray:
        """``[S + 1]``: the first row of ``structure`` of every spine, then the number of rows."""
        return freeze(np.append(self.roots, len(self.structure)).astype(np.int64))

    @property
    def has_mesh(self) -> np.ndarray:
        """bool ``[S]``: whether every spine has a mesh."""
        return np.diff(self.triangle_offsets) > 0

    @property
    def region_names(self) -> tuple[str, ...]:
        """The names of the types of the regions of a mesh, by their code."""
        return REGION_NAMES

    def is_empty(self, spine: int) -> bool:
        """Whether spine ``spine`` has no triangle (no mesh)."""
        offsets = self.triangle_offsets
        return int(offsets[spine]) == int(offsets[spine + 1])

    def get(self, spine: int) -> SpineMesh | None:
        """The mesh of a spine, or ``None`` for a spine without a mesh."""
        if self.is_empty(spine):
            return None
        v, t, r = self.vertex_offsets, self.triangle_offsets, self.region_offsets
        first, stop = int(r[spine]), int(r[spine + 1])
        structure = self._group.rows("structure", first, stop).astype(np.int64)
        structure[:, 2] = np.where(structure[:, 2] >= 0, structure[:, 2] - first, -1)
        return SpineMesh(
            spine,
            self._group.rows("vertices", int(v[spine]), int(v[spine + 1])),
            self._group.rows("triangles", int(t[spine]), int(t[spine + 1])),
            structure,
            self.region_names,
        )

    @cached_property
    def bounds(self) -> dict[str, np.ndarray]:
        """The group ``meshes/bounds``, with ``aabb`` ``[S, 6]``, ``obb/center`` ``[S, 3]``, ``obb/axes`` and
        ``obb/orientations`` ``[S, 3, 3]``, ``obb/extents`` ``[S, 3]``, in the local frame (the
        orientations in the neuron frame); NaN for a spine without a box."""
        return _read_all(self._group.child("bounds"))


# The trees: skeleton reference frames and profile morphologies --------------------------------------------------------


class _Tree:
    """A group of per-spine trees without offsets: root section ``s`` is spine ``s``."""

    def __init__(self, group: Group, number_rows_dataset: str, parent_column: int):
        self._group = group
        self._rows_dataset = number_rows_dataset
        self._parent_column = parent_column

    @property
    def attributes(self) -> dict[str, Any]:
        return self._group.attributes()

    def dataset_attributes(self, name: str) -> dict[str, Any]:
        return self._group.attributes(name)

    @property
    def structure(self) -> np.ndarray:
        """int32 ``[L, 2 or 3]``: the offset of the first point, (the type,) the parent section: the offsets and
        the parents are global rows (-1 for a root)."""
        return self._group.read("structure")

    @cached_property
    def roots(self) -> np.ndarray:
        """The root section of every spine."""
        return freeze(np.flatnonzero(self.structure[:, self._parent_column] < 0))

    @cached_property
    def section_offsets(self) -> np.ndarray:
        """``[S + 1]``: the first section of every spine, then the number of sections."""
        return freeze(np.append(self.roots, len(self.structure)).astype(np.int64))

    @cached_property
    def row_offsets(self) -> np.ndarray:
        """``[S + 1]``: the first row (point) of every spine, then the number of rows."""
        number_rows = self._group.shape(self._rows_dataset)[0]
        return freeze(np.append(self.structure[self.roots, 0], number_rows).astype(np.int64))

    def range(self, spine: int) -> tuple[int, int, int, int]:
        """``(first_row, stop_row, first_section, stop_section)`` of a spine."""
        rows, sections = self.row_offsets, self.section_offsets
        return int(rows[spine]), int(rows[spine + 1]), int(sections[spine]), int(sections[spine + 1])

    def rows(self, name: str, spine: int) -> np.ndarray:
        first, stop, _, _ = self.range(spine)
        return self._group.rows(name, first, stop)

    def section_rows(self, name: str, spine: int) -> np.ndarray:
        _, _, first, stop = self.range(spine)
        return self._group.rows(name, first, stop)


class _SpineSections:
    """The sections of one spine, with the global rows of ``structure`` made local to the spine."""

    def __init__(self, structure: np.ndarray, first_row: int, first_section: int, number_rows: int, parent_column: int):
        structure = np.asarray(structure)
        self.starts = (structure[:, 0] - first_row).astype(np.int64)
        self.stops = np.append(self.starts[1:], number_rows).astype(np.int64)
        parents = structure[:, parent_column].astype(np.int64)
        self.parents = np.where(parents >= 0, parents - first_section, -1)
        #: The type of every section (its region); 0 (undefined) for a tree without types.
        self.types = structure[:, 1].astype(np.int64) if structure.shape[1] == 3 else np.zeros(len(structure), np.int64)
        #: Whether every section is a terminal one: nobody's parent.
        self.terminal = ~np.isin(np.arange(len(self.starts)), self.parents)

    def __len__(self) -> int:
        return len(self.starts)


class SkeletonReferenceFrameSection:
    """A section of the skeleton reference frame of a spine."""

    def __init__(self, skeleton_reference_frame: SpineSkeletonReferenceFrame, index: int):
        self._skeleton_reference_frame = skeleton_reference_frame
        self.index = index
        sections = skeleton_reference_frame._sections
        #: The parent section, local to the spine; -1 for the root.
        self.parent = int(sections.parents[index])
        self._start = int(sections.starts[index])
        #: The row after the last point of the section, among the points of the spine.
        self.stop = int(sections.stops[index])

    def __repr__(self) -> str:
        return f"SkeletonReferenceFrameSection({self.index}, parent={self.parent}, points={self.stop - self._start})"

    @property
    def is_terminal(self) -> bool:
        """Whether the section has no child section in the skeleton reference frame of its spine."""
        return bool(self._skeleton_reference_frame._sections.terminal[self.index])

    @property
    def points(self) -> np.ndarray:
        """``[n, 4]``: x, y, z, diameter of the points of the section."""
        return self._skeleton_reference_frame.points[self._start : self.stop]

    @property
    def xyz(self) -> np.ndarray:
        """``[n, 3]``: the positions of the points of the section."""
        return self.points[:, :3]

    @property
    def diameter(self) -> np.ndarray:
        """``[n]``: the diameter of the points of the section."""
        return self.points[:, 3]


class SpineSkeletonReferenceFrame:
    """The skeleton reference frame of one spine (``/spines/skeleton_reference_frames``), in its local frame."""

    def __init__(
        self,
        spine: int,
        points: np.ndarray,
        structure: np.ndarray,
        first_point: int,
        first_section: int,
        to_neuron_frame: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.spine = spine
        #: float32 ``[K, 4]``: x, y, z, diameter.
        self.points = points
        #: The rows of ``structure``, unchanged (global offset and parent).
        self.structure = structure
        self.first_point = first_point
        self.first_section = first_section
        self._sections = _SpineSections(structure, first_point, first_section, len(points), parent_column=1)
        self._to_neuron_frame = to_neuron_frame

    def __repr__(self) -> str:
        return (
            f"SpineSkeletonReferenceFrame(spine={self.spine}, points={len(self.points)}, "
            f"sections={len(self._sections)})"
        )

    @property
    def xyz(self) -> np.ndarray:
        """``[n, 3]``: the positions of the points of the skeleton reference frame."""
        return self.points[:, :3]

    @property
    def diameter(self) -> np.ndarray:
        """``[n]``: the diameter of the points of the skeleton reference frame."""
        return self.points[:, 3]

    @property
    def number_sections(self) -> int:
        """The number of sections of the skeleton reference frame of the spine."""
        return len(self._sections)

    @property
    def section_parents(self) -> np.ndarray:
        """The parent of every section, local to the spine; -1 for the root."""
        return self._sections.parents

    @property
    def sections(self) -> list[SkeletonReferenceFrameSection]:
        """The sections of the skeleton reference frame of the spine, with their parents local to the spine."""
        return [SkeletonReferenceFrameSection(self, i) for i in range(len(self._sections))]

    def _append_to(self, morphology: morphio.mut.Morphology, frame: str) -> None:
        xyz = _frame(self.xyz, frame, self._to_neuron_frame)
        s = self._sections
        _append_tree(morphology, xyz, self.diameter, s.starts, s.stops, s.parents, s.types)

    def to_morphio(self, frame: str = "local") -> morphio.mut.Morphology:
        """The skeleton reference frame as a MorphIO morphology (``morphio.mut.Morphology``) with one root section:
        the sections have the type ``undefined``. In the local frame of the spine, or with ``frame="neuron"`` in the
        neuron frame.

        Raises:
            ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
            ValueError: The frame is neither ``"local"`` nor ``"neuron"``, or it is ``"neuron"`` for a skeleton
                reference frame that does not know the frame of its spine.
        """
        require_morphio()
        import morphio.mut

        morphology = morphio.mut.Morphology()
        self._append_to(morphology, frame)
        return morphology


def _frame(xyz: np.ndarray, frame: str, to_neuron_frame: Callable[[np.ndarray], np.ndarray] | None) -> np.ndarray:
    _check_frame(frame)
    if frame == "local":
        return xyz
    if to_neuron_frame is None:
        raise ValueError("This view does not know the frame of its spine: ask the spine for it (spine.morphology).")
    return to_neuron_frame(xyz)


class SpineSkeletonReferenceFrames(_Tree):
    """``/spines/skeleton_reference_frames``: the skeleton reference frames of all the spines."""

    def __init__(self, group: Group):
        super().__init__(group, "points", parent_column=1)

    @property
    def points(self) -> np.ndarray:
        """float32 ``[K, 4]``: x, y, z, diameter."""
        return self._group.read("points")

    def is_empty(self, spine: int) -> bool:
        """Whether the spine has no skeleton reference frame: its one point is the placeholder of NaN."""
        first, stop, _, _ = self.range(spine)
        return stop - first == 1 and bool(np.isnan(self._group.row("points", first)[0]))

    def get(
        self, spine: int, to_neuron_frame: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> SpineSkeletonReferenceFrame | None:
        """The skeleton reference frame of a spine, or ``None`` when it has none."""
        if self.is_empty(spine):
            return None
        first_point, _, first_section, _ = self.range(spine)
        return SpineSkeletonReferenceFrame(
            spine,
            self.rows("points", spine),
            self.section_rows("structure", spine),
            first_point,
            first_section,
            to_neuron_frame,
        )


#: The per-point datasets of ``/spines/morphologies``.
_POINT_DATASETS = (
    "points",
    "regions",
    "diameters",
    "perimeters",
    "tangents",
    "ellipses",
    "profiles",
    "path_distances_from_section_start",
)


class ProfileSection:
    """A section of the profile morphology of a spine: views of the rows of its points. All its points are of
    one region, the ``type`` of the section."""

    def __init__(self, morphology: SpineMorphology, index: int):
        self._morphology = morphology
        self.index = index
        sections = morphology._sections
        #: The region of the section (0 undefined, 1 base, 2 neck, 3 head).
        self.type = int(sections.types[index])
        #: The parent section, local to the spine; -1 for the root section.
        self.parent = int(sections.parents[index])
        self._start = int(sections.starts[index])
        #: The row after the last point of the section, among the points of the spine.
        self.stop = int(sections.stops[index])

    def __repr__(self) -> str:
        return (
            f"ProfileSection({self.index}, type={self.type_name}, parent={self.parent}, "
            f"terminal={self.is_terminal}, points={self.stop - self._start})"
        )

    def _rows(self, name: str) -> np.ndarray:
        return getattr(self._morphology, name)[self._start : self.stop]

    @property
    def type_name(self) -> str:
        """The name of the region (``undefined``, ``base``, ``neck`` or ``head``)."""
        return REGION_NAMES[self.type] if 0 <= self.type < len(REGION_NAMES) else f"type_{self.type}"

    @property
    def is_terminal(self) -> bool:
        """Whether the section is a terminal one (nobody's parent)."""
        return bool(self._morphology._sections.terminal[self.index])

    #: float32 ``[n, 4]``: x, y, z, effective diameter of the points of the section (a view).
    points = property(lambda self: self._rows("points"))
    #: ``[n, 3]``: the positions of the points of the section.
    xyz = property(lambda self: self._rows("xyz"))
    #: ``[n]``: the effective diameter of the points of the section.
    diameter = property(lambda self: self._rows("diameter"))
    #: float32 ``[n, 3]``: minimum, maximum, mean diameter of the profiles; NaN when not measured.
    diameters = property(lambda self: self._rows("diameters"))
    #: float32 ``[n]``: the length of the contour of every profile; NaN without a profile.
    perimeters = property(lambda self: self._rows("perimeters"))
    #: float32 ``[n, 5]``: semi_major, semi_minor, major axis x, y, z.
    ellipses = property(lambda self: self._rows("ellipses"))
    #: float32 ``[n, R, 3]``: the contour of every profile; NaN without a ring.
    profiles = property(lambda self: self._rows("profiles"))
    #: float32 ``[n, 3]``: the unit normal of the profile plane, towards the tip.
    tangents = property(lambda self: self._rows("tangents"))
    #: uint8 ``[n]``: the region of every point, the ``type`` of the section.
    regions = property(lambda self: self._rows("regions"))
    #: float32 ``[n]``: the distance along the section from its start.
    path_distances_from_section_start = property(lambda self: self._rows("path_distances_from_section_start"))


class SpineMorphology:
    """The morphology of one spine rebuilt from its cross-sectional profiles (``/spines/morphologies``).

    A point is one profile. All the per-point arrays have the same number of rows. Coordinates are in the local
    frame of the spine. The sections have one region each (base, neck or head); a branched spine has a section per
    neck and per head.
    """

    def __init__(
        self,
        spine: int,
        nodes: dict[str, np.ndarray],
        structure: np.ndarray,
        first_point: int,
        first_section: int,
        to_neuron_frame: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self.spine = spine
        self.first_point = first_point
        self.first_section = first_section
        #: float32 ``[P, 4]``: x, y, z (the center of the profile), effective diameter.
        self.points: np.ndarray = nodes["points"]
        #: uint8 ``[P]``: the region of every point (0 undefined, 1 base, 2 neck, 3 head).
        self.regions: np.ndarray = nodes["regions"]
        #: float32 ``[P, 3]``: minimum, maximum, mean diameter of every profile; NaN when not measured.
        self.diameters: np.ndarray = nodes["diameters"]
        #: float32 ``[P]``: the length of the contour of every profile; NaN without a profile.
        self.perimeters: np.ndarray = nodes["perimeters"]
        #: float32 ``[P, 3]``: the unit normal of the profile plane, towards the tip.
        self.tangents: np.ndarray = nodes["tangents"]
        #: float32 ``[P, 5]``: semi_major, semi_minor, major axis x, y, z.
        self.ellipses: np.ndarray = nodes["ellipses"]
        #: float32 ``[P, R, 3]``: the contour of every profile; NaN without a ring.
        self.profiles: np.ndarray = nodes["profiles"]
        #: float32 ``[P]``: the distance along the section from its start.
        self.path_distances_from_section_start: np.ndarray = nodes["path_distances_from_section_start"]
        #: The rows of ``structure``, unchanged (global offset, type and parent).
        self.structure = structure
        self._sections = _SpineSections(structure, first_point, first_section, len(self.points), parent_column=2)
        self._to_neuron_frame = to_neuron_frame

    def __repr__(self) -> str:
        return f"SpineMorphology(spine={self.spine}, points={self.number_points}, sections={self.number_sections})"

    @property
    def number_points(self) -> int:
        """The number of points of the profile morphology of the spine."""
        return len(self.points)

    @property
    def xyz(self) -> np.ndarray:
        """``[n, 3]``: the positions of the points."""
        return self.points[:, :3]

    @property
    def diameter(self) -> np.ndarray:
        """The effective diameter of every profile (the fourth column of ``points``)."""
        return self.points[:, 3]

    @property
    def semi_axes(self) -> np.ndarray:
        """``[P, 2]``: semi_major, semi_minor."""
        return self.ellipses[:, :2]

    @property
    def major_axes(self) -> np.ndarray:
        """``[n, 3]``: the major axis of the ellipse of every point (``ellipses[:, 2:5]``)."""
        return self.ellipses[:, 2:5]

    @property
    def minor_axes(self) -> np.ndarray:
        """``tangent x major_axis``."""
        return np.cross(self.tangents, self.major_axes)

    def points_of(self, region: int) -> np.ndarray:
        """The rows of the points of a region (:data:`BASE`, :data:`NECK` or :data:`HEAD`)."""
        return np.flatnonzero(self.regions == region)

    @property
    def number_sections(self) -> int:
        """The number of sections of the profile morphology of the spine."""
        return len(self._sections)

    @property
    def section_types(self) -> np.ndarray:
        """The region of every section (0 undefined, 1 base, 2 neck, 3 head)."""
        return self._sections.types

    @property
    def section_parents(self) -> np.ndarray:
        """The parent of every section, local to the spine; -1 for the root."""
        return self._sections.parents

    @property
    def section_terminal(self) -> np.ndarray:
        """Whether every section is a terminal one."""
        return self._sections.terminal

    @property
    def number_terminals(self) -> int:
        """The number of terminal sections (sections without children)."""
        return int(np.count_nonzero(self._sections.terminal))

    @property
    def sections(self) -> list[ProfileSection]:
        """The sections of the profile morphology, with their parents local to the spine."""
        return [ProfileSection(self, i) for i in range(len(self._sections))]

    def _append_to(self, morphology: morphio.mut.Morphology, frame: str) -> None:
        xyz = _frame(self.xyz, frame, self._to_neuron_frame)
        s = self._sections
        _append_tree(morphology, xyz, self.diameter, s.starts, s.stops, s.parents, s.types)

    def to_morphio(self, frame: str = "local") -> morphio.mut.Morphology:
        """The profile morphology as a MorphIO morphology (``morphio.mut.Morphology``) with one root section. The
        sections have the type of their region: ``spine`` (base), ``spine_neck``, ``spine_head`` or ``undefined``.
        In the local frame of the spine, or with ``frame="neuron"`` in the neuron frame.

        Raises:
            ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
            ValueError: The frame is neither ``"local"`` nor ``"neuron"``, or it is ``"neuron"`` for a morphology
                that does not know the frame of its spine.
        """
        require_morphio()
        import morphio.mut

        morphology = morphio.mut.Morphology()
        self._append_to(morphology, frame)
        return morphology


class SpineMorphologies(_Tree):
    """``/spines/morphologies``: the profile morphologies of all the spines, and three values per spine
    (``flatnesses``, ``path_distance_to_soma``, ``euclidean_distance_to_soma``)."""

    def __init__(self, group: Group):
        super().__init__(group, "points", parent_column=2)

    @property
    def ring_points(self) -> int:
        """The points of every profile ring, the second dimension of ``profiles``."""
        return int(self._group.shape("profiles")[1])

    def point_dataset(self, name: str) -> np.ndarray:
        """A whole per-point dataset (``points``, ``diameters``, ``profiles``, ...)."""
        if name not in _POINT_DATASETS:
            raise KeyError(f"Unknown point dataset [ {name} ]; they are {_POINT_DATASETS}.")
        return self._group.read(name)

    points = property(lambda self: self.point_dataset("points"))
    regions = property(lambda self: self.point_dataset("regions"))
    diameters = property(lambda self: self.point_dataset("diameters"))
    perimeters = property(lambda self: self.point_dataset("perimeters"))
    tangents = property(lambda self: self.point_dataset("tangents"))
    ellipses = property(lambda self: self.point_dataset("ellipses"))
    profiles = property(lambda self: self.point_dataset("profiles"))
    path_distances_from_section_start = property(lambda self: self.point_dataset("path_distances_from_section_start"))

    @property
    def section_types(self) -> np.ndarray:
        """The region of every section (the second column of ``structure``)."""
        return self.structure[:, 1]

    def is_empty(self, spine: int) -> bool:
        """Whether the spine has no profiles: its one section is of type 0 (undefined), with a placeholder point."""
        _, _, first, stop = self.range(spine)
        return stop - first == 1 and int(self.structure[first, 1]) == UNDEFINED

    def get(
        self, spine: int, to_neuron_frame: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> SpineMorphology | None:
        """The profile morphology of a spine, or ``None`` when it was not analyzed from profiles."""
        if self.is_empty(spine):
            return None
        first_point, _, first_section, _ = self.range(spine)
        nodes = {name: self.rows(name, spine) for name in _POINT_DATASETS}
        return SpineMorphology(
            spine, nodes, self.section_rows("structure", spine), first_point, first_section, to_neuron_frame
        )


# Spines -------------------------------------------------------------------------------------------------


def _distance_to_nearest(points: np.ndarray, others: np.ndarray) -> np.ndarray:
    """The distance of every one of ``points`` ``[N, 3]`` to the nearest of ``others`` ``[M, 3]``."""
    nearest = np.empty(len(points))
    for start in range(0, len(points), 2048):
        block = points[start : start + 2048]
        nearest[start : start + len(block)] = np.sqrt(((block[:, None, :] - others[None]) ** 2).sum(-1)).min(axis=1)
    return nearest


class Spine:
    """One spine: its properties, its attachment to the morphology, and access to its profile morphology,
    skeleton reference frame and mesh."""

    def __init__(self, spines: Spines, index: int):
        self._spines = spines
        #: The row of the spine, its index.
        self.index = index

    def __repr__(self) -> str:
        return f"Spine({self.index}, type={self.type}, valid={self.valid}, mesh={'yes' if self.has_mesh else 'no'})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Spine) and other._spines is self._spines and other.index == self.index

    def __hash__(self) -> int:
        return hash((id(self._spines), self.index))

    def _column(self, name: str) -> Any:
        return self._spines.table[name][self.index].item()

    # Properties -------------------------------------------------------------------------------------

    @property
    def type(self) -> str:
        """The name of the type (``mushroom``, ``thin``, ...)."""
        return str(self._column("type"))

    @property
    def type_letter(self) -> str:
        """The letter of the type of the spine in ``properties/type`` (``"m"`` for mushroom, ...)."""
        return str(self._column("type_letter"))

    @property
    def valid(self) -> bool:
        """Whether the spine is valid (``invalidity == 0``)."""
        return bool(self._column("valid"))

    @property
    def invalidity(self) -> str:
        """The name of the reason the spine is not valid (``valid``, ``no_mesh``, ...)."""
        return str(self._column("invalidity"))

    @property
    def invalidity_code(self) -> int:
        """The code of ``properties/invalidity`` (0 for a valid spine)."""
        return int(self._column("invalidity_code"))

    @property
    def mesh_index(self) -> int:
        """The number of the spine among the spines with a mesh; -1 without a mesh."""
        return int(self._column("mesh_index"))

    def record(self) -> dict[str, Any]:
        """The row of the spine in :attr:`Spines.table`."""
        return {name: column[self.index].item() for name, column in self._spines.table.items()}

    # The rows of the groups, and the frame of the spine ---------------------------------------------

    @property
    def properties(self) -> dict[str, Any]:
        """The row of the spine in ``/spines/properties``."""
        return {name: values[self.index] for name, values in self._spines.properties.items()}

    @property
    def attachment(self) -> dict[str, Any]:
        """The row of the spine in ``/spines/attachment``, in the neuron frame."""
        return {name: values[self.index] for name, values in self._spines.attachment.items()}

    @property
    def rotation(self) -> np.ndarray:
        """The rotation matrix ``[3, 3]`` of the spine frame."""
        return rotation_matrix(self._spines.attachment["rotation_quaternion"][self.index])

    @property
    def origin(self) -> np.ndarray:
        """The origin of the spine frame, ``afferent_surface``, shape ``[3]``."""
        a = self._spines.attachment
        return np.array([a[f"afferent_surface_{axis}"][self.index] for axis in "xyz"], dtype=np.float64)

    def to_neuron_frame(self, points: np.ndarray) -> np.ndarray:
        """Points ``[..., 3]`` of the local frame of the spine in the neuron frame."""
        return np.asarray(points, dtype=np.float64) @ self.rotation.T + self.origin

    @property
    def bounds(self) -> dict[str, np.ndarray]:
        """The row of the spine in ``meshes/bounds``."""
        return {name: values[self.index] for name, values in self._spines.meshes.bounds.items()}

    # The stored values of the spine: its row in the datasets of ``/spines``, read the first time it is used
    # (the whole dataset, for every spine, as :class:`Spines` does), then kept. NaN where the file stores NaN
    # (a spine without a mesh, a spine not on the morphology), -1 for an index that does not exist.

    # ``attachment``: where the spine is attached to the morphology, with the afferent names of SONATA, and the
    # rotation of its frame.
    @cached_property
    def rotation_quaternion(self) -> np.ndarray:
        """The rotation of the frame of the spine as stored, a quaternion ``[4]``; :attr:`rotation` is its matrix.
        From ``attachment/rotation_quaternion``."""
        return freeze(np.asarray(self._spines.rotation_quaternions[self.index], dtype=np.float64))

    @cached_property
    def afferent_section_id(self) -> int:
        """The section of the morphology the spine is attached to, numbered as in SONATA, the row of
        ``/morphology/<neuron>/structure``, so ``neuron.sections[afferent_section_id - 1]`` is the section. A spine
        may be on any section, or on the soma (0, which is not a section). -1 for a spine that is not on the
        morphology. From ``attachment/afferent_section_id``."""
        return int(self._spines.afferent_section_id[self.index])

    @cached_property
    def afferent_section_pos(self) -> float:
        """The position of the attachment along the section, from 0 (its first sample) to 1 (its last), as a
        fraction of its length; NaN for a spine not on the morphology. From ``attachment/afferent_section_pos``."""
        return float(self._spines.afferent_section_pos[self.index])

    @cached_property
    def afferent_segment_id(self) -> int:
        """The segment of the section the spine is attached to, from 0; -1 for a spine not on the morphology. From
        ``attachment/afferent_segment_id``."""
        return int(self._spines.afferent_segment_id[self.index])

    @cached_property
    def afferent_segment_offset(self) -> float:
        """The distance from the start of the segment to the attachment, along the segment, in µm; NaN for a spine
        not on the morphology. From ``attachment/afferent_segment_offset``."""
        return float(self._spines.afferent_segment_offset[self.index])

    @cached_property
    def afferent_center_x(self) -> float:
        """The x of the attachment projected on the centerline of the dendrite, in µm; NaN for a spine not on the
        morphology. From ``attachment/afferent_center_x``."""
        return float(self._spines.afferent_center_x[self.index])

    @cached_property
    def afferent_center_y(self) -> float:
        """The y of the attachment projected on the centerline of the dendrite, in µm; NaN for a spine not on the
        morphology. From ``attachment/afferent_center_y``."""
        return float(self._spines.afferent_center_y[self.index])

    @cached_property
    def afferent_center_z(self) -> float:
        """The z of the attachment projected on the centerline of the dendrite, in µm; NaN for a spine not on the
        morphology. From ``attachment/afferent_center_z``."""
        return float(self._spines.afferent_center_z[self.index])

    @cached_property
    def afferent_surface_x(self) -> float:
        """The x of the point of the surface of the dendrite where the spine starts, in µm, the origin of the frame
        of the spine. Never NaN. From ``attachment/afferent_surface_x``."""
        return float(self._spines.afferent_surface_x[self.index])

    @cached_property
    def afferent_surface_y(self) -> float:
        """The y of the point of the surface of the dendrite where the spine starts, in µm. Never NaN. From
        ``attachment/afferent_surface_y``."""
        return float(self._spines.afferent_surface_y[self.index])

    @cached_property
    def afferent_surface_z(self) -> float:
        """The z of the point of the surface of the dendrite where the spine starts, in µm. Never NaN. From
        ``attachment/afferent_surface_z``."""
        return float(self._spines.afferent_surface_z[self.index])

    # The values of the spine in ``morphologies`` that are one per spine.
    @cached_property
    def flatness(self) -> float:
        """The flatness of the spine, from its profiles; NaN for a spine not analyzed from them. From
        ``morphologies/flatnesses``."""
        return float(self._spines.flatnesses[self.index])

    @cached_property
    def path_distance_to_soma(self) -> float:
        """The path distance along the arbor from its root to the spine, in µm; NaN for a spine that is not on the
        morphology. From ``morphologies/path_distance_to_soma``."""
        return float(self._spines.path_distances_to_soma[self.index])

    @cached_property
    def euclidean_distance_to_soma(self) -> float:
        """The straight distance from the soma node of the skeleton to the point where the spine starts, in µm. From
        ``morphologies/euclidean_distance_to_soma``."""
        return float(self._spines.euclidean_distances_to_soma[self.index])

    # The box of the mesh (``meshes/bounds``), in the local frame of the spine.
    @cached_property
    def aabb(self) -> np.ndarray:
        """The axis-aligned bounding box of the mesh, shape ``[6]``, ``xmin, ymin, zmin, xmax, ymax, zmax``, in µm; NaN
        without a mesh. From ``meshes/bounds/aabb``."""
        return freeze(np.asarray(self._spines.aabbs[self.index], dtype=np.float64))

    @cached_property
    def obb_center(self) -> np.ndarray:
        """The center of the oriented bounding box, ``[3]``, in µm. From ``meshes/bounds/obb/center``."""
        return freeze(np.asarray(self._spines.obb_centers[self.index], dtype=np.float64))

    @cached_property
    def obb_axes(self) -> np.ndarray:
        """The axes of the oriented bounding box, ``[3, 3]`` (one unit axis per row, the long axis of the spine
        first). From ``meshes/bounds/obb/axes``."""
        return freeze(np.asarray(self._spines.obb_axes[self.index], dtype=np.float64))

    @cached_property
    def obb_extents(self) -> np.ndarray:
        """The side lengths of the oriented bounding box along its axes, ``[3]``, in µm. From
        ``meshes/bounds/obb/extents``."""
        return freeze(np.asarray(self._spines.obb_extents[self.index], dtype=np.float64))

    @cached_property
    def obb_orientations(self) -> np.ndarray:
        """The axes of the oriented bounding box in the neuron frame, ``[3, 3]``. From
        ``meshes/bounds/obb/orientations``."""
        return freeze(np.asarray(self._spines.obb_orientations[self.index], dtype=np.float64))

    @property
    def length(self) -> float:
        """The length of the spine, the long side of its oriented bounding box (``obb_extents[0]``), in µm; NaN
        for a spine without a box. From ``meshes/bounds/obb/extents``."""
        return float(self.obb_extents[0])

    # Data -------------------------------------------------------------------------------------------

    @property
    def has_mesh(self) -> bool:
        """Whether the spine has a mesh (``/spines/meshes``)."""
        return not self._spines.meshes.is_empty(self.index)

    @property
    def has_skeleton_reference_frame(self) -> bool:
        """Whether the spine has a skeleton reference frame (``/spines/skeleton_reference_frames``)."""
        return not self._spines.skeleton_reference_frames.is_empty(self.index)

    @property
    def has_profiles(self) -> bool:
        """Whether the spine has a profile morphology (``/spines/morphologies``)."""
        return not self._spines.morphologies.is_empty(self.index)

    @property
    def mesh(self) -> SpineMesh | None:
        """The mesh of the spine, ``None`` when it has none."""
        return self._spines.meshes.get(self.index)

    @property
    def skeleton_reference_frame(self) -> SpineSkeletonReferenceFrame | None:
        """The skeleton reference frame of the spine (``/spines/skeleton_reference_frames``), ``None`` when it has
        none."""
        return self._spines.skeleton_reference_frames.get(self.index, self.to_neuron_frame)

    @property
    def morphology(self) -> SpineMorphology | None:
        """The morphology made from the profiles (``/spines/morphologies``), ``None`` when it has none."""
        return self._spines.morphologies.get(self.index, self.to_neuron_frame)

    # The heads and the necks ------------------------------------------------------------------------
    # A spine has one head (a mushroom), several (a branched spine, a head on each branch) or none (a filopodium).
    # The same holds for the necks. A part is a region of the mesh and a section of the profile morphology of the same
    # region, in the order of the sections. When the mesh has a region for every part, those are the parts; when it
    # has a single region for all of them, as the files have today, its triangles are shared out among the parts:
    # every triangle goes to the part whose points of the morphology are nearest to it.
    def _mesh_regions_of(self, region: int) -> list[MeshRegion]:
        """The regions of the mesh of a type (``HEAD``, ``NECK``) that have triangles; none without a mesh."""
        mesh = self.mesh if self.has_mesh else None
        return [] if mesh is None else [r for r in mesh.regions_of(region) if r.number_triangles]

    def _profile_sections_of(self, region: int) -> list[ProfileSection]:
        """The sections of the profile morphology of a region, in the order of the sections; none without profiles."""
        morphology = self.morphology if self.has_profiles else None
        return [] if morphology is None else [s for s in morphology.sections if s.type == region]

    def _number_of_parts(self, region: int) -> int:
        in_mesh = self._mesh_regions_of(region)
        if len(in_mesh) > 1:
            return len(in_mesh)
        return max(len(self._profile_sections_of(region)), len(in_mesh))

    def _faces_of_parts(self, region: int) -> list[np.ndarray]:
        name = REGION_NAMES[region]
        mesh = self.mesh
        if mesh is None:
            raise ValueError(f"Spine {self.index} ({self.type}) has no mesh.")
        in_mesh = self._mesh_regions_of(region)
        if not in_mesh:
            raise ValueError(f"Spine {self.index} ({self.type}) has no {name} in its mesh.")
        if len(in_mesh) > 1:
            return [np.asarray(r.triangles) for r in in_mesh]
        triangles = np.asarray(in_mesh[0].triangles)
        sections = self._profile_sections_of(region)
        if len(sections) <= 1:
            return [triangles]
        centers = np.asarray(mesh.vertices, dtype=np.float64)[triangles].mean(axis=1)
        nearest = np.stack([_distance_to_nearest(centers, np.asarray(s.xyz, dtype=np.float64)) for s in sections])
        owner = nearest.argmin(axis=0)
        return [triangles[owner == k] for k in range(len(sections))]

    @property
    def number_of_heads(self) -> int:
        """The number of heads of the spine, given by the head regions of its mesh when it has more than one, else
        the head sections of its profile morphology, else the head region of its mesh (1) or none (0). 0 for a spine
        without a mesh and without profiles."""
        return self._number_of_parts(HEAD)

    @property
    def number_of_necks(self) -> int:
        """The number of necks of the spine, given by the neck regions of its mesh when it has more than one, else
        the neck sections of its profile morphology, else the neck region of its mesh (1) or none (0). A stubby spine
        has none."""
        return self._number_of_parts(NECK)

    def head_faces(self) -> list[np.ndarray]:
        """The faces of every head, head 1 first: ``[n, 3]`` triangles with the vertex indices of
        ``spine.mesh.vertices``. Every triangle of the head regions of the mesh is in one head. Raises ``ValueError``
        when the spine has no mesh or no head."""
        return self._faces_of_parts(HEAD)

    def neck_faces(self) -> list[np.ndarray]:
        """The faces of every neck, neck 1 first: ``[n, 3]`` triangles with the vertex indices of
        ``spine.mesh.vertices``. Raises ``ValueError`` when the spine has no mesh or no neck."""
        return self._faces_of_parts(NECK)


class Spines(Sequence[Spine]):
    """The spines of a neuron, indexed by their row (their index)."""

    #: The class of the spines. A package that extends the readers sets it to its subclass of :class:`Spine`.
    spine_class: type[Spine] = Spine

    def __init__(self, group: Group):
        self._group = group

    def __repr__(self) -> str:
        return f"Spines({len(self)} spines, {self.number_spines_with_mesh} with a mesh)"

    # Attributes -----------------------------------------------------------------------------------

    @property
    def attributes(self) -> dict[str, Any]:
        """The attributes of ``/spines`` (``number_spines``, ``frame``, ``units``)."""
        return self._group.attributes()

    @property
    def number_spines(self) -> int:
        """The number of spines, from the ``number_spines`` attribute or the rows of ``properties/type``."""
        return int(self.attributes.get("number_spines", self._group.shape("properties/type")[0]))

    @property
    def number_spines_with_mesh(self) -> int:
        """The number of spines that have a mesh."""
        return int(np.count_nonzero(self.meshes.has_mesh))

    @property
    def frame(self) -> str | None:
        """The ``frame`` attribute of ``/spines``, a sentence that states the frames of the datasets."""
        return self.attributes.get("frame")

    # The sequence ---------------------------------------------------------------------------------

    def __len__(self) -> int:
        return self.number_spines

    @overload
    def __getitem__(self, index: int) -> Spine: ...
    @overload
    def __getitem__(self, index: slice) -> list[Spine]: ...

    def __getitem__(self, index: int | slice) -> Spine | list[Spine]:
        if isinstance(index, slice):
            return [self.spine_class(self, i) for i in range(len(self))[index]]
        if isinstance(index, bool):
            raise TypeError("Spine indices must be integers or slices, not bool.")
        try:
            position = operator.index(index)
        except TypeError:
            raise TypeError(f"Spine indices must be integers or slices, not {type(index).__name__}.") from None
        count = len(self)
        if not -count <= position < count:
            raise IndexError(f"Spine {position} is out of range ({count} spines).")
        return self.spine_class(self, position % count)

    def get(self, index: int) -> Spine | None:
        """The spine ``index``, or ``None`` when there is no such spine: the index is below 0 or not below
        ``len(spines)``. Unlike ``spines[index]``, it never raises ``IndexError``, and a negative index is out of range
        (it does not count from the last spine), so ``spines.get(i - 1)`` is ``None`` for the first spine.

        Raises:
            TypeError: ``index`` is not an integer (a float, a string or a bool is a mistake, not an index out of
                range).
        """
        if isinstance(index, bool):
            raise TypeError("Spine indices must be integers, not bool.")
        try:
            position = operator.index(index)
        except TypeError:
            raise TypeError(f"Spine indices must be integers, not {type(index).__name__}.") from None
        return self.spine_class(self, position) if 0 <= position < len(self) else None

    def __iter__(self) -> Iterator[Spine]:
        return (self.spine_class(self, i) for i in range(len(self)))

    def filter(
        self, *, type: str | Sequence[str] | None = None, valid: bool | None = None, has_mesh: bool | None = None
    ) -> list[Spine]:
        """The spines that match every criterion given (``type`` by name).

        Raises:
            ValueError: A ``type`` is not the name of a spine type of the file (:attr:`type_names`).
        """
        mask = np.ones(len(self), dtype=bool)
        if type is not None:
            wanted = [type] if isinstance(type, str) else list(type)
            unknown = [name for name in wanted if not isinstance(name, str) or name not in self.type_names]
            if unknown:
                raise ValueError(
                    f"Unknown spine type [ {', '.join(map(repr, unknown))} ]: use one of {', '.join(self.type_names)}."
                )
            mask &= np.isin(self.table["type"], wanted)
        if valid is not None:
            mask &= self.table["valid"] == valid
        if has_mesh is not None:
            mask &= self.meshes.has_mesh == has_mesh
        return [self.spine_class(self, int(i)) for i in np.flatnonzero(mask)]

    # The groups -----------------------------------------------------------------------------------

    @cached_property
    def properties(self) -> dict[str, np.ndarray]:
        """``/spines/properties``, one array of ``S`` rows per dataset, as stored (the type as its letter)."""
        return _read_all(self._group.child("properties"))

    @cached_property
    def attachment(self) -> dict[str, np.ndarray]:
        """``/spines/attachment``, one array of ``S`` rows per dataset, in the neuron frame."""
        return _read_all(self._group.child("attachment"))

    @cached_property
    def morphologies(self) -> SpineMorphologies:
        """The group ``/spines/morphologies``, the profile morphology of every spine."""
        return SpineMorphologies(self._group.child("morphologies"))

    @cached_property
    def skeleton_reference_frames(self) -> SpineSkeletonReferenceFrames:
        """The group ``/spines/skeleton_reference_frames``, the skeleton reference frame of every spine."""
        return SpineSkeletonReferenceFrames(self._group.child("skeleton_reference_frames"))

    @cached_property
    def meshes(self) -> SpineMeshes:
        """The group ``/spines/meshes``, the meshes of every spine, their regions and their bounds."""
        return SpineMeshes(self._group.child("meshes"))

    @cached_property
    def type_names(self) -> tuple[str, ...]:
        """The names of the spine types of the file (``mushroom``, ``thin``, ...), from the ``type_names`` attribute of
        ``properties/type``, or :data:`SPINE_TYPES`. A spine whose letter is not listed has the type ``undefined``."""
        stored = self._group.child("properties").attributes("type").get("type_names", SPINE_TYPES)
        return tuple(dict.fromkeys([*map(str, stored), "undefined"]))

    @cached_property
    def table(self) -> dict[str, np.ndarray]:
        """The properties of the spines, one array of ``S`` rows per column, namely ``type`` (the name),
        ``type_letter``, ``valid``, ``invalidity`` (the name), ``invalidity_code`` and ``mesh_index`` (the number
        among the spines with a mesh, -1 without one)."""
        properties = self._group.child("properties")
        letters = np.asarray(properties.read("type")).astype(str)
        type_letters = list(properties.attributes("type").get("type_letters", SPINE_TYPE_LETTERS))
        names = dict(zip(type_letters, self.type_names, strict=False))
        codes = np.asarray(properties.read("invalidity")).astype(np.int64)
        reasons = list(properties.attributes("invalidity").get("invalidity_names", INVALIDITY_NAMES))
        has_mesh = self.meshes.has_mesh
        mesh_index = np.where(has_mesh, np.cumsum(has_mesh) - 1, -1)
        table = {
            "type": np.array([names.get(letter, "undefined") for letter in letters], dtype=str),
            "type_letter": letters,
            "valid": codes == 0,
            "invalidity": np.array([reasons[c] if 0 <= c < len(reasons) else "other" for c in codes], dtype=str),
            "invalidity_code": codes,
            "mesh_index": mesh_index,
        }
        return {key: freeze(value) for key, value in table.items()}

    # The stored values of every spine: one array of ``S`` values per dataset, read the first time it is used
    # (``functools.cached_property``), then kept.

    # The properties (``properties``), one array of ``S`` values per column of :attr:`table`.

    @property
    def types(self) -> np.ndarray:
        """The name of the type of every spine (``mushroom``, ``thin``, ...), shape ``[S]``."""
        return self.table["type"]

    @property
    def type_letters(self) -> np.ndarray:
        """The letter of the type of every spine, as stored in ``properties/type``, shape ``[S]``."""
        return self.table["type_letter"]

    @property
    def valid(self) -> np.ndarray:
        """Whether every spine is valid (``invalidity == 0``), shape ``[S]``."""
        return self.table["valid"]

    @property
    def invalidities(self) -> np.ndarray:
        """The name of the reason every spine is not valid (``valid``, ``no_mesh``, ...), shape ``[S]``."""
        return self.table["invalidity"]

    @property
    def invalidity_codes(self) -> np.ndarray:
        """The code of ``properties/invalidity`` of every spine (0 for a valid spine), shape ``[S]``."""
        return self.table["invalidity_code"]

    @property
    def mesh_indices(self) -> np.ndarray:
        """The number of every spine among the spines with a mesh; -1 without a mesh, shape ``[S]``."""
        return self.table["mesh_index"]

    # ``attachment``: where every spine is attached to the morphology, with the afferent names of SONATA, and the
    # rotation of its frame.
    @cached_property
    def rotation_quaternions(self) -> np.ndarray:
        """The rotation of the frame of every spine as stored, a quaternion of shape ``[S, 4]``;
        :attr:`Spine.rotation` is the matrix of one spine. From ``attachment/rotation_quaternion``."""
        return self.attachment["rotation_quaternion"]

    @cached_property
    def afferent_section_id(self) -> np.ndarray:
        """The section of the morphology every spine is attached to, numbered as in SONATA (the row of
        ``/morphology/<neuron>/structure``); -1 for a spine that is not on the morphology: ``[S]``. From
        ``attachment/afferent_section_id``."""
        return self.attachment["afferent_section_id"]

    @cached_property
    def afferent_section_pos(self) -> np.ndarray:
        """The position of the attachment of every spine along its section, from 0 to 1, shape ``[S]``. From
        ``attachment/afferent_section_pos``."""
        return self.attachment["afferent_section_pos"]

    @cached_property
    def afferent_segment_id(self) -> np.ndarray:
        """The segment of its section every spine is attached to; -1 for a spine not on the morphology, shape ``[S]``.
        From ``attachment/afferent_segment_id``."""
        return self.attachment["afferent_segment_id"]

    @cached_property
    def afferent_segment_offset(self) -> np.ndarray:
        """The distance from the start of the segment to the attachment of every spine, in µm, shape ``[S]``. From
        ``attachment/afferent_segment_offset``."""
        return self.attachment["afferent_segment_offset"]

    @cached_property
    def afferent_center_x(self) -> np.ndarray:
        """The x of the attachment of every spine projected on the centerline of the dendrite, in µm, shape
        ``[S]``. From ``attachment/afferent_center_x``."""
        return self.attachment["afferent_center_x"]

    @cached_property
    def afferent_center_y(self) -> np.ndarray:
        """The y of the attachment of every spine projected on the centerline of the dendrite, in µm, shape
        ``[S]``. From ``attachment/afferent_center_y``."""
        return self.attachment["afferent_center_y"]

    @cached_property
    def afferent_center_z(self) -> np.ndarray:
        """The z of the attachment of every spine projected on the centerline of the dendrite, in µm, shape
        ``[S]``. From ``attachment/afferent_center_z``."""
        return self.attachment["afferent_center_z"]

    @cached_property
    def afferent_surface_x(self) -> np.ndarray:
        """The x of the point of the surface of the dendrite where every spine starts, in µm, shape ``[S]``. From
        ``attachment/afferent_surface_x``."""
        return self.attachment["afferent_surface_x"]

    @cached_property
    def afferent_surface_y(self) -> np.ndarray:
        """The y of the point of the surface of the dendrite where every spine starts, in µm, shape ``[S]``. From
        ``attachment/afferent_surface_y``."""
        return self.attachment["afferent_surface_y"]

    @cached_property
    def afferent_surface_z(self) -> np.ndarray:
        """The z of the point of the surface of the dendrite where every spine starts, in µm, shape ``[S]``. From
        ``attachment/afferent_surface_z``."""
        return self.attachment["afferent_surface_z"]

    # The values of ``morphologies`` that are one per spine.
    @cached_property
    def flatnesses(self) -> np.ndarray:
        """The flatness of every spine, from its profiles, shape ``[S]``. From ``morphologies/flatnesses``."""
        return self._group.child("morphologies").read("flatnesses")

    @cached_property
    def path_distances_to_soma(self) -> np.ndarray:
        """The path distance along the arbor from its root to every spine, in µm; NaN for a spine that is not on
        the morphology: ``[S]``. From ``morphologies/path_distance_to_soma``."""
        return self._group.child("morphologies").read("path_distance_to_soma")

    @cached_property
    def euclidean_distances_to_soma(self) -> np.ndarray:
        """The straight distance from the soma node of the skeleton to the point where every spine starts, in µm:
        ``[S]``. From ``morphologies/euclidean_distance_to_soma``."""
        return self._group.child("morphologies").read("euclidean_distance_to_soma")

    # The box of the mesh (``meshes/bounds``), in the local frame of the spine.
    @cached_property
    def aabbs(self) -> np.ndarray:
        """The axis-aligned bounding box of every mesh, shape ``[S, 6]``, ``xmin, ymin, zmin, xmax, ymax, zmax``, in µm.
        From ``meshes/bounds/aabb``."""
        return self.meshes.bounds["aabb"]

    @cached_property
    def obb_centers(self) -> np.ndarray:
        """The center of the oriented bounding box of every mesh, in µm, shape ``[S, 3]``. From
        ``meshes/bounds/obb/center``."""
        return self.meshes.bounds["obb/center"]

    @cached_property
    def obb_axes(self) -> np.ndarray:
        """The axes of the oriented bounding box of every mesh (one unit axis per row, the long axis of the spine
        first): ``[S, 3, 3]``. From ``meshes/bounds/obb/axes``."""
        return self.meshes.bounds["obb/axes"]

    @cached_property
    def obb_extents(self) -> np.ndarray:
        """The side lengths of the oriented bounding box of every mesh along its axes, in µm, shape ``[S, 3]``. From
        ``meshes/bounds/obb/extents``."""
        return self.meshes.bounds["obb/extents"]

    @cached_property
    def obb_orientations(self) -> np.ndarray:
        """The axes of the oriented bounding box of every mesh in the neuron frame, shape ``[S, 3, 3]``. From
        ``meshes/bounds/obb/orientations``."""
        return self.meshes.bounds["obb/orientations"]

    @property
    def lengths(self) -> np.ndarray:
        """The length of every spine, the long side of its oriented bounding box (``obb_extents[:, 0]``), in µm; NaN
        for a spine without a box: ``[S]``."""
        return self.obb_extents[:, 0]

    # MorphIO --------------------------------------------------------------------------------------

    def to_morphio(self, frame: str = "local") -> morphio.mut.Morphology:
        """The spines as a MorphIO morphology (``morphio.mut.Morphology``), one root section per spine, from their
        profile morphologies: the sections have the type of their region (``spine``, ``spine_neck`` or
        ``spine_head``). A spine without a profile morphology has no root section. In the local frame of each spine,
        or with ``frame="neuron"`` in the neuron frame. MorphIO does not read ``/spines`` itself.

        Raises:
            ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
            ValueError: The frame is neither ``"local"`` nor ``"neuron"``.
        """
        require_morphio()
        import morphio.mut

        _check_frame(frame)
        morphology = morphio.mut.Morphology()
        for spine in self:
            view = spine.morphology
            if view is not None:
                view._append_to(morphology, frame)
        return morphology

    def load_all(self) -> None:
        """Reads every spine dataset, so that per-spine access no longer reads the file."""
        self._group.preload()
