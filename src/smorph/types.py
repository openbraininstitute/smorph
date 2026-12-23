"""The section types of the arbors (``structure[:, 1]``) and the arbor types.

:class:`SectionType` is an ``IntEnum``: its members are equal to the codes of the file, so they compare
with the arrays directly (``arbors.section_types == SectionType.AXON``). The type of an arbor is the
type of its root section, so the arbor types are the section types without the soma
(:data:`ARBOR_TYPES`). The codes are those of MorphIO, and ``UNDEFINED`` (0) is MorphIO's code for a branch of no
known type: a valid type of a section and of an arbor.

The soma code (``SectionType.SOMA``) only describes row 0 of ``structure``, the soma (its samples are the soma
contour). The soma is not a section of the arbors, so a function that takes a type rejects it.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import IntEnum

import numpy as np

__all__ = ["ARBOR_TYPES", "DENDRITES", "SECTION_TYPES", "SectionType", "TypeArgument"]


class SectionType(IntEnum):
    """The type of a section, or of an arbor (the type of its root section).

    The values are the codes of ``structure[:, 1]`` of the format, those of MorphIO. ``UNDEFINED`` is a branch of
    no known type. ``SOMA`` is the code of row 0, the soma; it is never the type of a section or of an arbor.
    """

    #: A branch of no known type (code 0).
    UNDEFINED = 0
    #: The soma (code 1), row 0 of ``structure``; never a section.
    SOMA = 1
    #: An axon (code 2).
    AXON = 2
    #: A basal dendrite (code 3).
    BASAL_DENDRITE = 3
    #: An apical dendrite (code 4).
    APICAL_DENDRITE = 4

    @property
    def label(self) -> str:
        """The name for a figure or a table (``"basal dendrite"``)."""
        return self.name.lower().replace("_", " ")

    @classmethod
    def parse(cls, value: SectionType | int | np.integer | str) -> SectionType:
        """A member from itself, its code (``3``) or its name, in any case, with ``_`` or spaces
        (``"BASAL_DENDRITE"``, ``"basal_dendrite"``, ``"basal dendrite"``).

        Raises:
            ValueError: The value is not a section type.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            key = value.strip().upper().replace(" ", "_")
            if key in cls.__members__:
                return cls[key]
        elif (
            isinstance(value, (int, np.integer))
            and not isinstance(value, bool)
            and int(value) in cls._value2member_map_
        ):
            return cls(int(value))
        names = ", ".join(member.name for member in cls)
        raise ValueError(f"Unknown section type [ {value!r} ]: use one of {names} (or its code).")

    @classmethod
    def codes(cls, types: TypeArgument = None) -> tuple[int, ...]:
        """The codes of a ``type`` argument: ``None`` for every arbor type (:data:`ARBOR_TYPES`, ``UNDEFINED``
        included), one type, or a collection of types (``DENDRITES``).

        Raises:
            ValueError: A value is not a section type, or it is ``SOMA``: the soma is not a section.
        """
        if types is None:
            return tuple(int(t) for t in ARBOR_TYPES)
        if isinstance(types, (SectionType, int, np.integer, str)):
            types = [types]
        parsed = [cls.parse(t) for t in types]
        if cls.SOMA in parsed:
            raise ValueError("The soma is not a section of the arbors: choose AXON, BASAL_DENDRITE or APICAL_DENDRITE.")
        if not parsed:
            raise ValueError("Give at least one section type.")
        return tuple(dict.fromkeys(int(t) for t in parsed))


#: The names of the codes of ``structure[:, 1]`` (``SectionType`` in lower case). Code 1 is the soma,
#: which is not a section.
SECTION_TYPES = {int(member): member.name.lower() for member in SectionType}

#: The types of the sections and of the arbors, every section type but the soma.
ARBOR_TYPES = (SectionType.UNDEFINED, SectionType.AXON, SectionType.BASAL_DENDRITE, SectionType.APICAL_DENDRITE)

#: The two dendrite types, for a ``type`` argument (``arbors.sections.of_type(DENDRITES)``).
DENDRITES = (SectionType.BASAL_DENDRITE, SectionType.APICAL_DENDRITE)

#: What a ``type`` argument accepts, ``None`` (every type), a :class:`SectionType`, its code, its name,
#: or a collection of them.
TypeArgument = SectionType | int | np.integer | str | Iterable[SectionType | int | np.integer | str] | None
