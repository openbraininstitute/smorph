"""The arbors: ``/morphology/<neuron>/arbors`` (``points``, ``structure``) and ``/morphology/detail/arbors`` (the
details of every sample).
A sample is one row of ``points``: ``N`` rows, in the neuron frame, in micrometers. A section is one row of
``structure`` (``offset, type, parent``): ``M`` rows, and its samples run from its offset to the offset of the next
section. An arbor is a root section (a section that starts at the soma, ``parent == -1``) and every section below it.
**The soma is not a section, and its points are not samples:** they are :class:`smorph.Soma`. ``points`` and
``structure`` have no row for it.
**The sections are numbered as MorphIO numbers them:** section ``i`` is row ``i`` of ``structure``, so
``arbors.sections[i]`` is ``morphology.section(i)`` of MorphIO, and the parent of a root section is -1. The sections
are stored depth-first, so that the numbers are those of the MorphIO morphology that
:meth:`Arbors.to_morphio` builds. The methods that take or return a section (:meth:`Arbors.section_range`,
:meth:`Arbors.section_children`, :meth:`Arbors.section_of_sample`, :meth:`Arbors.section_of_branch`) use its number.
**The details have the rows of the samples:** ``diameters``, ``profiles``, ``ellipses``, ``profile_status``,
``perimeter`` and ``path_distances_from_section_start`` have ``N`` rows, so row ``i`` of each is the sample ``i`` of
``points``. A :class:`~smorph.Section` gives the rows of its own samples.
A section is a :class:`~smorph.Section` (``_section.py``), and the sections of the arbors are a
:class:`~smorph.Sections` (``_sections.py``). The types of the sections and of the arbors are
:class:`SectionType`: ``UNDEFINED``, ``AXON``, ``BASAL_DENDRITE``, ``APICAL_DENDRITE``. A ``section_type``
argument takes a member, its code, its name, or a collection of them (``DENDRITES``).
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._group import Group, freeze
from ._morphio import to_morphio, write_morphio
from ._section import Section
from ._sections import Sections
from ._soma import Soma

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
    (:attr:`sections`) are views of them. The soma is not a section and its points are not samples: see
    the module documentation.
    """

    #: The class of the sections (:attr:`sections`). A package that extends the readers sets it to its
    #: subclass of :class:`Section`.
    section_class: type[Section] = Section
    #: The datasets of ``/morphology/<neuron>/arbors``; the others are in ``/morphology/detail/arbors``.
    _NEURON_DATASETS = ("points", "structure")

    def __init__(self, neuron: Group, detail: Group):
        self._neuron = neuron
        self._group = detail

    def __repr__(self) -> str:
        roots = int((self.section_parents == -1).sum())
        return f"Arbors(arbors={roots}, sections={self.number_sections}, samples={self.number_samples})"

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
    def number_samples(self) -> int:
        """``N``, the rows of ``points`` and of every per-sample dataset."""
        return int(self._neuron.shape("points")[0])

    @property
    def number_sections(self) -> int:
        """``M``, the rows of ``structure`` and of every per-section dataset: ``len(arbors.sections)``."""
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

    # Per sample -----------------------------------------------------------------------------------
    @property
    def points(self) -> np.ndarray:
        """float32 ``[N, 4]``: x, y, z, effective diameter (``/morphology/<neuron>/arbors/points``)."""
        return self._read("points")

    @property
    def xyz(self) -> np.ndarray:
        """``[N, 3]``."""
        return self.points[:, :3]

    @property
    def effective_diameters(self) -> np.ndarray:
        """``[N]``: the fourth column of ``points``, the effective diameter of every sample (the diameter of
        the circle with the area of its cross-section; the node diameter without a profile)."""
        return self.points[:, 3]

    @property
    def effective_radii(self) -> np.ndarray:
        """``[N]``: half the effective diameter of every sample (:attr:`effective_diameters`)."""
        return self.points[:, 3] / 2.0

    @property
    def diameters(self) -> np.ndarray:
        """float32 ``[N, 3]``: minimum (the diameter of the node), maximum, mean."""
        return self._read("diameters")

    @property
    def profiles(self) -> np.ndarray:
        """float32 ``[N, ring_points, 3]``: the contour of every sample, NaN without a profile."""
        return self._read("profiles")

    @property
    def ellipses(self) -> np.ndarray:
        """float32 ``[N, 12]``: the fitted ellipses, NaN without a profile (see ``ELLIPSE_COLUMNS``)."""
        return self._read("ellipses")

    @property
    def profile_status(self) -> np.ndarray:
        """uint8 ``[N]``: 0 none, 1 measured, 2 interpolated."""
        return self._read("profile_status")

    @cached_property
    def has_profile(self) -> np.ndarray:
        """bool ``[N]``."""
        return freeze(self.profile_status != NO_PROFILE)

    @property
    def perimeter(self) -> np.ndarray:
        """float32 ``[N]``: the perimeter of the contour, NaN without a profile."""
        return self._read("perimeter")

    @property
    def path_distances_from_section_start(self) -> np.ndarray:
        """float32 ``[N]``: the distance of every sample along its section, from its first sample."""
        return self._read("path_distances_from_section_start")

    # The columns of the ellipses ------------------------------------------------------------------
    def ellipse_column(self, name: str) -> np.ndarray:
        """A column of ``ellipses`` by name: ``semi_major``, ``semi_minor``, ``orientation``,
        ``center``, ``tangent`` or ``normal``."""
        return self.ellipses[:, ELLIPSE_COLUMNS[name]]

    @property
    def tangents(self) -> np.ndarray:
        """``[N, 3]``: the unit direction of the branch at every sample."""
        return self.ellipse_column("tangent")

    @property
    def normals(self) -> np.ndarray:
        """``[N, 3]``: the parallel-transported (Bishop) normal at every sample."""
        return self.ellipse_column("normal")

    # Per section ----------------------------------------------------------------------------------
    @property
    def structure(self) -> np.ndarray:
        """int64 ``[M, 3]``: offset, type, parent (``/morphology/<neuron>/arbors/structure``). Row ``i`` is the
        section ``i``; the parent is -1 for a root section."""
        return self._read("structure")

    @property
    def section_offsets(self) -> np.ndarray:
        """``[M]``: the first sample of every section."""
        return self.structure[:, 0]

    @property
    def section_types(self) -> np.ndarray:
        """``[M]``: the code of the type of every section (compare with :class:`SectionType`)."""
        return self.structure[:, 1]

    @property
    def section_parents(self) -> np.ndarray:
        """``[M]``: the number of the parent of every section, -1 for a root section."""
        return self.structure[:, 2]

    @property
    def section_branch(self) -> np.ndarray:
        """int64 ``[M]``: the skeleton branch of every section."""
        return self._read("section_branch")

    @cached_property
    def section_stops(self) -> np.ndarray:
        """The row after the last sample of every section."""
        offsets = self.section_offsets
        return freeze(np.append(offsets[1:], self.number_samples).astype(offsets.dtype))

    def _check_section(self, section: int) -> int:
        """The number of a section, checked."""
        if not 0 <= section < self.number_sections:
            raise IndexError(f"Section {section} is out of range ({self.number_sections} sections, numbered from 0).")
        return int(section)

    def section_range(self, section: int) -> tuple[int, int]:
        """``(start, stop)``: the rows of the samples of a section (given by its number)."""
        number = self._check_section(section)
        return int(self.section_offsets[number]), int(self.section_stops[number])

    @cached_property
    def _children(self) -> list[list[int]]:
        children: list[list[int]] = [[] for _ in range(self.number_sections)]
        for number, parent in enumerate(self.section_parents.tolist()):
            if parent >= 0:
                children[parent].append(number)
        return children

    def section_children(self, section: int) -> list[int]:
        """The numbers of the children of a section (given by its number)."""
        return self._children[self._check_section(section)]

    @cached_property
    def sections(self) -> Sections:
        """The sections, numbered as MorphIO numbers them (0 to ``M - 1``, section ``i`` being row ``i`` of
        ``structure``)."""
        return Sections(self)

    def section_of_sample(self, sample: int) -> int:
        """The number of the section that holds a sample.
        Raises:
            IndexError: The sample is out of range.
        """
        if not 0 <= sample < self.number_samples:
            raise IndexError(f"Sample {sample} is out of range ({self.number_samples} samples).")
        return int(np.searchsorted(self.section_offsets, sample, side="right") - 1)

    # MorphIO --------------------------------------------------------------------------------------
    def to_morphio(
        self, mutable: bool = False, soma: Soma | None = None
    ) -> morphio.Morphology | morphio.mut.Morphology:
        """The arbors as a MorphIO morphology: immutable (``morphio.Morphology``), or mutable
        (``morphio.mut.Morphology``) with ``mutable=True``.
        The morphology is built from ``points`` and ``structure``: MorphIO does not read the file. Section ``i``
        is the MorphIO section ``i`` (the sections are stored depth-first, which is the numbering of an immutable
        MorphIO morphology). The soma of the morphology is that of ``soma`` (:class:`Soma`: one point is a
        single-point soma, three or more are a contour); without it, the morphology has no soma. MorphIO stores the
        points as float32, and holds none of the details of the samples.
        Raises:
            ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
            FormatError: The soma has two points: MorphIO takes one point, or three or more.
        """
        return to_morphio(self, mutable, soma)

    def write_morphio_morphology(
        self, prefix: str | Path, formats: Iterable[str] | None = None, soma: Soma | None = None
    ) -> list[Path]:
        """Writes the arbors as MorphIO files ``<prefix>.h5``, ``<prefix>.swc`` and ``<prefix>.asc`` (or the
        ``formats`` asked for), and returns their paths.

        Without ``formats``, every format MorphIO can write for this morphology is written: a single-point soma has
        no HDF5 or ASC file, as those need a contour. SWC is written without unifurcations, which MorphIO does not
        write.

        Raises:
            ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
            ValueError: A format is not ``"h5"``, ``"swc"`` or ``"asc"``.
            FormatError: The soma has two points, or MorphIO cannot write a format asked for with this soma.
        """
        return write_morphio(self, prefix, formats, soma)

    def section_of_branch(self, branch: int) -> int | None:
        """The number of the section of a final skeleton branch (``section_branch == branch``), or ``None``."""
        found = np.flatnonzero(self.section_branch == branch)
        return int(found[0]) if len(found) else None
