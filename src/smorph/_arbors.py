"""The arbors: ``/morphology/<neuron>`` (``points``, ``structure``) and ``/morphology/detail/arbors``
(the details of every sample).

``/morphology/<neuron>``, named after the neuron (the root attribute ``neuron``: a string without ``/``, and not
``detail``, the group of the details), has the layout of an ``.h5``
morphology, and its two datasets are contiguous and uncompressed, so that MorphIO reads the group itself
(``morphio.Collection(path).load(f"morphology/{neuron}")``, which :meth:`Arbors.to_morphio` does). The fourth
column of ``points`` is the effective diameter (the node diameter for a sample without a profile). A sample is
one row of ``points`` (the details of ``/morphology/detail/arbors`` have no row for the soma contour, see
below). A section is one row of ``structure``; its samples
run from its offset to the offset of the next section. An arbor is a root section (a section that starts
at the soma, ``parent == 0``) and every section below it.

**The soma is not a section.** Row 0 of ``structure`` is the soma: its samples are the soma contour, one
point per root, with diameter 0 (:attr:`Arbors.soma_contour`). :attr:`Arbors.sections` does not hold it.

**The sections are numbered as MorphIO numbers them, without the soma:** section ``i`` is row ``i + 1`` of
``structure``, so ``arbors.sections[i]`` is ``morphology.section(i)`` of MorphIO, and the number of the parent of a
root is -1. The datasets and the per-section arrays (``structure``, ``section_offsets``, ``section_types``,
``section_parents``, ``section_branch``) are as stored, row 0 included, so ``array[i + 1]`` is section ``i``. The
methods that take or return a section (:meth:`Arbors.section_range`, :meth:`Arbors.section_children`,
:meth:`Arbors.section_of_sample`, :meth:`Arbors.section_of_branch`) use its number.

**The details have no row for the soma contour.** ``points`` has ``N`` rows, the soma contour included. The
per-sample details (``diameters``, ``profiles``, ``ellipses``, ``profile_status``, ``perimeter`` and
``path_distances_from_section_start``) have ``D = N - c`` rows, with ``c`` the soma contour samples
(:attr:`Arbors.number_soma_contour_samples`): row ``j`` of them is the sample ``j + c`` of ``points``. So they
have no NaN for the soma, and the details of the sample ``i`` of ``points`` are the row ``i - c``
(:meth:`Arbors.detail_row`). The sections and their samples (:attr:`Section.sample_range`) are rows of
``points``, and a :class:`~smorph.Section` does the shift for its details. The surface of the soma is
:class:`smorph.Soma`.

A section is a :class:`~smorph.Section` (``_section.py``), and the sections of the arbors are a
:class:`~smorph.Sections` (``_sections.py``). The types of the sections and of the arbors are
:class:`SectionType`: ``UNDEFINED``, ``AXON``, ``BASAL_DENDRITE``, ``APICAL_DENDRITE``. A ``section_type``
argument takes a member, its code, its name, or a collection of them (``DENDRITES``).
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

from ._group import Group, freeze
from ._morphio import to_morphio
from ._section import Section
from ._sections import Sections

if TYPE_CHECKING:
    import morphio
    import morphio.mut

__all__ = ["ELLIPSE_COLUMNS", "INTERPOLATED", "MEASURED", "NO_PROFILE", "Arbors"]

#: The values of ``profile_status``.
NO_PROFILE, MEASURED, INTERPOLATED = 0, 1, 2

#: The columns of ``ellipses``. The major axis is not stored; it is
#: ``cos(orientation) normal + sin(orientation) (tangent x normal)``.
ELLIPSE_COLUMNS = {
    "semi_major": 0,
    "semi_minor": 1,
    "orientation": 2,
    "center": slice(3, 6),
    "tangent": slice(6, 9),
    "normal": slice(9, 12),
}


class Arbors:
    """The samples and the sections of the arbors, in the neuron frame, in micrometers.

    The whole-neuron arrays are read from the file the first time they are used. The sections
    (:attr:`sections`) are views of them. The soma is not a section and its node is not a sample: see
    the module documentation.
    """

    #: The class of the sections (:attr:`sections`). A package that extends the readers sets it to its
    #: subclass of :class:`Section`.
    section_class: type[Section] = Section

    #: The datasets of ``/morphology/<neuron>``; the others are in ``/morphology/detail/arbors``.
    _NEURON_DATASETS = ("points", "structure")

    def __init__(self, neuron: Group, detail: Group):
        self._neuron = neuron
        self._group = detail

    def __repr__(self) -> str:
        roots = int((self.section_parents[1:] == 0).sum())
        samples = self.number_sample_rows - self.number_soma_contour_samples
        return f"Arbors(arbors={roots}, sections={self.number_section_rows - 1}, samples={samples})"

    def _source(self, name: str) -> Group:
        return self._neuron if name in self._NEURON_DATASETS else self._group

    def _read(self, name: str) -> np.ndarray:
        return self._source(name).read(name)

    def preload(self) -> None:
        """Reads every dataset of the two groups (not the loops), so that the files can be closed."""
        self._neuron.preload()
        self._group.preload(exclude=("loops",))

    # Attributes -----------------------------------------------------------------------------------

    @property
    def attributes(self) -> dict[str, Any]:
        """The attributes of ``/morphology/detail/arbors``."""
        return self._group.attributes()

    def dataset_attributes(self, name: str) -> dict[str, Any]:
        """The attributes (``columns``, ``units``) of one dataset."""
        return self._source(name).attributes(name)

    @property
    def number_sample_rows(self) -> int:
        """``N``, the rows of ``points`` and of every per-sample dataset, **the soma contour included**:
        the samples of the sections are the rows after it."""
        return int(self._neuron.shape("points")[0])

    @property
    def number_section_rows(self) -> int:
        """``M``, the rows of ``structure`` and of every per-section dataset, **the soma included**:
        there are ``M - 1`` sections (``len(arbors.sections)``)."""
        return int(self._neuron.shape("structure")[0])

    @property
    def ring_points(self) -> int:
        """The points of every profile ring, the second dimension of ``profiles``."""
        return int(self._group.shape("profiles")[1])

    @property
    def smoothing_radius(self) -> int | None:
        """The half-width, in samples, of the Gaussian window that smooths the ``orientation`` of the ellipses along
        each section, so that the major axis does not jump between neighbouring samples; 0 leaves the measured
        angle of every sample. It applies to ``orientation`` only."""
        value = self.attributes.get("smoothing_radius")
        return None if value is None else int(value)

    # The soma contour -----------------------------------------------------------------------------

    @property
    def number_soma_contour_samples(self) -> int:
        """The samples of the soma section (row 0 of ``structure``), the soma contour, one per root."""
        return int(self.section_stops[0]) if self.number_section_rows else 0

    @property
    def soma_contour(self) -> np.ndarray:
        """``[k, 3]``: the points of the soma contour, the first rows of ``points``."""
        return np.asarray(self.points[: self.number_soma_contour_samples, :3])

    # Per sample -----------------------------------------------------------------------------------

    @property
    def points(self) -> np.ndarray:
        """float64 ``[N, 4]``: x, y, z, effective diameter (``/morphology/<neuron>/points``). The first rows
        are the soma contour."""
        return self._read("points")

    @property
    def xyz(self) -> np.ndarray:
        """``[N, 3]``."""
        return self.points[:, :3]

    @property
    def effective_diameters(self) -> np.ndarray:
        """``[N]``: the fourth column of ``points``, the effective diameter of every sample (the diameter of
        the circle with the area of its cross-section; the node diameter without a profile; 0 for the soma
        contour)."""
        return self.points[:, 3]

    @property
    def effective_radii(self) -> np.ndarray:
        """``[N]``: half the effective diameter of every sample (:attr:`effective_diameters`)."""
        return self.points[:, 3] / 2.0

    # The details: no row for the soma contour ------------------------------------------------------

    @property
    def number_detail_rows(self) -> int:
        """``D = N - c``, the rows of the details (the samples that are not the soma contour)."""
        return int(self._group.shape("profile_status")[0])

    def detail_row(self, sample: int) -> int:
        """The row of the details of a sample of ``points``: ``sample - c``, with ``c`` the soma contour samples.

        Raises:
            IndexError: The sample is out of range.
            ValueError: The sample is a point of the soma contour, which has no details.
        """
        if not 0 <= sample < self.number_sample_rows:
            raise IndexError(f"Sample {sample} is out of range ({self.number_sample_rows} rows).")
        contour = self.number_soma_contour_samples
        if sample < contour:
            raise ValueError(f"Sample {sample} is a point of the soma contour, which has no details.")
        return sample - contour

    @property
    def diameters(self) -> np.ndarray:
        """float32 ``[D, 3]``: minimum (the diameter of the node), maximum, mean."""
        return self._read("diameters")

    @property
    def profiles(self) -> np.ndarray:
        """float32 ``[D, ring_points, 3]``: the contour of every sample, NaN without a profile."""
        return self._read("profiles")

    @property
    def ellipses(self) -> np.ndarray:
        """float32 ``[D, 12]``: the fitted ellipses, NaN without a profile (see ``ELLIPSE_COLUMNS``)."""
        return self._read("ellipses")

    @property
    def profile_status(self) -> np.ndarray:
        """uint8 ``[D]``: 0 none, 1 measured, 2 interpolated."""
        return self._read("profile_status")

    @cached_property
    def has_profile(self) -> np.ndarray:
        """bool ``[D]``."""
        return freeze(self.profile_status != NO_PROFILE)

    @property
    def perimeter(self) -> np.ndarray:
        """float32 ``[D]``: the perimeter of the contour, NaN without a profile."""
        return self._read("perimeter")

    @property
    def path_distances_from_section_start(self) -> np.ndarray:
        """float32 ``[D]``: the distance of every sample along its section, from its first sample."""
        return self._read("path_distances_from_section_start")

    # The columns of the ellipses ------------------------------------------------------------------

    def ellipse_column(self, name: str) -> np.ndarray:
        """A column of ``ellipses`` by name: ``semi_major``, ``semi_minor``, ``orientation``,
        ``center``, ``tangent`` or ``normal``."""
        return self.ellipses[:, ELLIPSE_COLUMNS[name]]

    @property
    def tangents(self) -> np.ndarray:
        """``[D, 3]``: the unit direction of the branch at every sample."""
        return self.ellipse_column("tangent")

    @property
    def normals(self) -> np.ndarray:
        """``[D, 3]``: the parallel-transported (Bishop) normal at every sample."""
        return self.ellipse_column("normal")

    # Per section ----------------------------------------------------------------------------------

    @property
    def structure(self) -> np.ndarray:
        """int64 ``[M, 3]``: offset, type, parent (``/morphology/<neuron>/structure``). Row 0 is the soma."""
        return self._read("structure")

    @property
    def section_offsets(self) -> np.ndarray:
        """``[M]``: the first sample of every section."""
        return self.structure[:, 0]

    @property
    def section_types(self) -> np.ndarray:
        """``[M]``: the code of the type of every section (compare with :class:`SectionType`); 1 for row
        0, the soma."""
        return self.structure[:, 1]

    @property
    def section_parents(self) -> np.ndarray:
        """``[M]``: the parent of every section, 0 for a root section, -1 for row 0 (the soma)."""
        return self.structure[:, 2]

    @property
    def section_branch(self) -> np.ndarray:
        """int64 ``[M]``: the skeleton branch of every section, -1 for row 0 (the soma)."""
        return self._read("section_branch")

    @cached_property
    def section_stops(self) -> np.ndarray:
        """The row after the last sample of every section."""
        offsets = self.section_offsets
        return freeze(np.concatenate((offsets[1:], self.number_sample_rows), axis=None, dtype=offsets.dtype))

    def _row(self, section: int) -> int:
        """The row of ``structure`` of a section: its number plus one (row 0 is the soma)."""
        count = self.number_section_rows - 1
        if not 0 <= section < count:
            raise IndexError(f"Section {section} is out of range ({count} sections, numbered from 0).")
        return int(section) + 1

    def section_range(self, section: int) -> tuple[int, int]:
        """``(start, stop)``: the rows of the samples of a section (given by its number)."""
        row = self._row(section)
        return int(self.section_offsets[row]), int(self.section_stops[row])

    @cached_property
    def _children(self) -> list[list[int]]:
        children: list[list[int]] = [[] for _ in range(self.number_section_rows - 1)]
        for row, parent in enumerate(self.section_parents.tolist()):
            if row > 0 and parent > 0:
                children[parent - 1].append(row - 1)
        return children

    def section_children(self, section: int) -> list[int]:
        """The numbers of the children of a section (given by its number)."""
        self._row(section)
        return self._children[section]

    @cached_property
    def sections(self) -> Sections:
        """The sections, numbered as MorphIO numbers them (0 to ``M - 2``, section ``i`` being row ``i + 1`` of
        ``structure``). The soma is not one."""
        return Sections(self)

    def section_of_sample(self, sample: int) -> int:
        """The number of the section that holds a sample.

        Raises:
            IndexError: The sample is out of range.
            ValueError: The sample is a point of the soma contour, which is in no section.
        """
        if not 0 <= sample < self.number_sample_rows:
            raise IndexError(f"Sample {sample} is out of range ({self.number_sample_rows} rows).")
        row = int(np.searchsorted(self.section_offsets, sample, side="right") - 1)
        if row == 0:
            raise ValueError(f"Sample {sample} is a point of the soma contour, which is not in a section.")
        return row - 1

    # MorphIO --------------------------------------------------------------------------------------

    def to_morphio(self, mutable: bool = False) -> morphio.Morphology | morphio.mut.Morphology:
        """The arbors as a MorphIO morphology: immutable (``morphio.Morphology``), or mutable
        (``morphio.mut.Morphology``) with ``mutable=True``.

        MorphIO reads the group of the file, ``morphio.Collection(path).load(f"morphology/{neuron}")``: in a file
        of the format, ``points`` and ``structure`` are contiguous and uncompressed, which
        MorphIO's HDF5 can read. It opens the file by its path, so the neuron may be closed.

        Section ``i`` is the MorphIO section ``i``: the numbers are those of MorphIO, which
        numbers the sections from 0 without the soma, whose contour becomes the MorphIO soma. MorphIO stores the
        points as float32, and holds none of the details of the samples.

        Raises:
            ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
            FormatError: MorphIO cannot read the group: ``points`` or ``structure`` is compressed.
        """
        return to_morphio(self, mutable)

    def section_of_branch(self, branch: int) -> int | None:
        """The number of the section of a final skeleton branch (``section_branch == branch``), or ``None``."""
        found = np.flatnonzero(self.section_branch == branch)
        found = found[found > 0]
        return int(found[0]) - 1 if len(found) else None
