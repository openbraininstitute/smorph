"""The sections of the arbors, as a sequence numbered as MorphIO numbers the sections (without the soma)."""

from __future__ import annotations

import operator
from collections.abc import Iterator
from typing import TYPE_CHECKING, overload

import numpy as np

from ._section import Section
from ._types import SectionType, TypeArgument

if TYPE_CHECKING:
    from ._arbors import Arbors

__all__ = ["Sections"]


class Sections:
    """The sections of the arbors, numbered as MorphIO numbers them: ``sections[i]`` is ``morphology.section(i)``.

    The soma is not a section: the numbers are 0 to ``M - 2``, section ``i`` being row ``i + 1`` of ``structure``,
    and ``len(sections)`` is ``M - 1``. A negative index counts from the last section (``sections[-1]`` is
    section ``M - 2``), and a slice selects sections (``sections[0:2]`` is the first two).
    """

    def __init__(self, arbors: Arbors):
        self._arbors = arbors

    def __repr__(self) -> str:
        return f"Sections({len(self)} sections, numbered 0 to {len(self) - 1})"

    def __len__(self) -> int:
        return self._arbors.number_section_rows - 1

    @overload
    def __getitem__(self, index: int) -> Section: ...
    @overload
    def __getitem__(self, index: slice) -> list[Section]: ...

    def __getitem__(self, index: int | slice) -> Section | list[Section]:
        count = len(self)
        if isinstance(index, slice):
            return [self._arbors.section_class(self._arbors, i) for i in range(count)[index]]
        number = operator.index(index)
        if not -count <= number < count:
            raise IndexError(f"Section {index} is out of range ({count} sections, numbered from 0).")
        return self._arbors.section_class(self._arbors, number % count)

    def get(self, index: int) -> Section | None:
        """The section ``index`` (numbered as MorphIO numbers them), or ``None`` when there is no such section: the
        index is below 0 or not below ``len(sections)``. Unlike ``sections[index]``, it never raises ``IndexError``,
        and a negative index is out of range (it does not count from the last section).

        Raises:
            TypeError: ``index`` is not an integer (a float, a string or a bool is a mistake, not an index out of
                range).
        """
        if isinstance(index, bool):
            raise TypeError("Section indices must be integers, not bool.")
        try:
            number = operator.index(index)
        except TypeError:
            raise TypeError(f"Section indices must be integers, not {type(index).__name__}.") from None
        return self._arbors.section_class(self._arbors, number) if 0 <= number < len(self) else None

    def __iter__(self) -> Iterator[Section]:
        return (self._arbors.section_class(self._arbors, i) for i in range(len(self)))

    def __contains__(self, item: object) -> bool:
        if isinstance(item, Section):
            return item._arbors is self._arbors
        return isinstance(item, (int, np.integer)) and 0 <= int(item) < len(self)

    @property
    def indices(self) -> np.ndarray:
        """The numbers of the sections, ``0`` to ``M - 2``."""
        return np.arange(len(self))

    def of_type(self, section_type: TypeArgument) -> list[Section]:
        """The sections of a type: a :class:`SectionType` (``SectionType.BASAL_DENDRITE``), its code
        (3), its name (``"basal_dendrite"``), or a collection of them (``DENDRITES``).

        Raises:
            ValueError: An unknown type, or the soma, which is not a section.
        """
        codes = SectionType.codes(section_type)
        rows = np.flatnonzero(np.isin(self._arbors.section_types, codes))
        return [self[int(row) - 1] for row in rows if row != 0]
