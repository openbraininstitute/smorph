"""One section of the arbors, numbered as MorphIO numbers the sections: section ``i`` is row ``i + 1`` of
``/morphology/<neuron>/structure``, and the samples it covers.

A section runs from its offset to the offset of the next section, and its per-sample arrays are views of those
of :class:`~smorph.Arbors`. The soma (row 0) is not a section.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._types import SECTION_TYPES, SectionType

if TYPE_CHECKING:
    from ._arbors import Arbors

__all__ = ["Section"]


class Section:
    """One section: a view of the rows of its samples in the arrays of :class:`Arbors`.

    ``index`` is the number of the section, as MorphIO numbers it: 0 to ``M - 2``, without the soma. Section
    ``i`` is row ``i + 1`` of ``structure``, and ``Section.parent`` is the number of its parent, -1 for a root.
    """

    def __init__(self, arbors: Arbors, index: int):
        self._arbors = arbors
        #: The row of the section in ``structure`` (and in the per-section arrays): the number plus one.
        self._row = arbors._row(index)
        self.index = int(index)

    def __repr__(self) -> str:
        return f"Section({self.index}, type={self.type_name}, parent={self.parent}, samples={self.number_samples})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Section) and other._arbors is self._arbors and other.index == self.index

    def __hash__(self) -> int:
        return hash((id(self._arbors), self.index))

    # Structure ------------------------------------------------------------------------------------

    @property
    def arbors(self) -> Arbors:
        """The :class:`Arbors` the section belongs to."""
        return self._arbors

    @property
    def type(self) -> SectionType | int:
        """The :class:`SectionType` of the section (``UNDEFINED``, ``AXON``, ``BASAL_DENDRITE`` or
        ``APICAL_DENDRITE``), equal to its code (0, 2, 3, 4); the plain code when it is not a known type."""
        code = int(self._arbors.section_types[self._row])
        return SectionType(code) if code in SECTION_TYPES else code

    @property
    def type_name(self) -> str:
        """``"undefined"``, ``"axon"``, ``"basal_dendrite"`` or ``"apical_dendrite"``."""
        return SECTION_TYPES.get(int(self.type), f"type_{int(self.type)}")

    @property
    def parent(self) -> int:
        """The number of the parent section, -1 for a root section (it starts at the soma and has no parent
        section)."""
        parent = int(self._arbors.section_parents[self._row])
        return parent - 1 if parent > 0 else -1

    @property
    def parent_section(self) -> Section | None:
        """The parent section, ``None`` for a root section."""
        return None if self.parent < 0 else self._arbors.sections[self.parent]

    @property
    def children(self) -> list[Section]:
        """The sections that start at the end of this one."""
        return [self._arbors.sections[i] for i in self._arbors.section_children(self.index)]

    @property
    def number_children(self) -> int:
        """The number of child sections (0 for a terminal section, 2 at a bifurcation)."""
        return len(self._arbors.section_children(self.index))

    @property
    def is_root(self) -> bool:
        """Whether the section starts at the soma (the first section of an arbor)."""
        return self.parent == -1

    @property
    def is_terminal(self) -> bool:
        """Whether the section has no children (it ends at a tip)."""
        return self.number_children == 0

    @property
    def is_branch_point(self) -> bool:
        """Whether the section ends at a branch point (two children or more)."""
        return self.number_children >= 2

    @property
    def branch(self) -> int:
        """The skeleton branch of the section (``section_branch``)."""
        return int(self._arbors.section_branch[self._row])

    # Samples --------------------------------------------------------------------------------------

    @property
    def sample_range(self) -> tuple[int, int]:
        """``(start, stop)``: the rows of the samples of the section."""
        return self._arbors.section_range(self.index)

    @property
    def samples(self) -> slice:
        """The rows of the samples of the section, as a slice of the per-sample arrays."""
        return slice(*self.sample_range)

    @property
    def number_samples(self) -> int:
        """The samples of the section. The first sample of a section that is not a root is the last
        sample of its parent, repeated."""
        start, stop = self.sample_range
        return stop - start

    def _rows(self, name: str) -> np.ndarray:
        return getattr(self._arbors, name)[self.samples]

    def _detail_rows(self, name: str) -> np.ndarray:
        # The details have no row for the soma contour: the row of a sample is shifted by its samples.
        contour = self._arbors.number_soma_contour_samples
        start, stop = self.sample_range
        return getattr(self._arbors, name)[start - contour : stop - contour]

    @property
    def points(self) -> np.ndarray:
        """``[n, 4]``: x, y, z, effective diameter of the samples of the section."""
        return self._rows("points")

    @property
    def xyz(self) -> np.ndarray:
        """``[n, 3]``."""
        return self._rows("xyz")

    @property
    def effective_radii(self) -> np.ndarray:
        """``[n]``: half the effective diameter of the samples (the fourth column of ``points``)."""
        return self._rows("effective_radii")

    @property
    def diameters(self) -> np.ndarray:
        """``[n, 3]``: minimum (node diameter), maximum, mean."""
        return self._detail_rows("diameters")

    @property
    def profiles(self) -> np.ndarray:
        """``[n, ring_points, 3]``: the contours, NaN without a profile."""
        return self._detail_rows("profiles")

    @property
    def ellipses(self) -> np.ndarray:
        """``[n, 12]``: the fitted ellipses, NaN without a profile."""
        return self._detail_rows("ellipses")

    @property
    def profile_status(self) -> np.ndarray:
        """``[n]``: 0 none, 1 measured, 2 interpolated."""
        return self._detail_rows("profile_status")

    @property
    def has_profile(self) -> np.ndarray:
        """bool ``[n]``."""
        return self._detail_rows("has_profile")

    @property
    def perimeter(self) -> np.ndarray:
        """``[n]``: the perimeter of the contours, NaN without a profile."""
        return self._detail_rows("perimeter")

    @property
    def path_distances_from_section_start(self) -> np.ndarray:
        """``[n]``: the distance of every sample along the section, from its first sample."""
        return self._detail_rows("path_distances_from_section_start")
