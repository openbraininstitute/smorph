"""The coded values of the format: the section types of the arbors (``structure[:, 1]``) and the arbor types, the
profile status of the samples of the arbors, the regions of the spines, the spine types and the reasons of
invalidity.

:class:`SectionType` is an ``IntEnum``: its members are equal to the codes of the file, so they compare
with the arrays directly (``arbors.section_types == SectionType.AXON``). The type of an arbor is the
type of its root section, so the arbor types are the section types without the soma
(:data:`ARBOR_TYPES`). The codes are those of MorphIO, and ``UNDEFINED`` (0) is MorphIO's code for a branch of no
known type: a valid type of a section and of an arbor.

The soma code (``SectionType.SOMA``) only describes row 0 of ``structure``, the soma (its samples are the soma
contour). The soma is not a section of the arbors, so a function that takes a type rejects it.

:class:`ProfileStatus` and :class:`Region` are ``IntEnum`` too, equal to the codes of ``profile_status`` and of the
regions of the spines. The spine types and the reasons of invalidity are tuples of names by code, the defaults for a
file without the attributes that name them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import IntEnum

import numpy as np

__all__ = [
    "ARBOR_TYPES",
    "BASE",
    "DENDRITES",
    "HEAD",
    "INTERPOLATED",
    "INVALIDITY_NAMES",
    "MEASURED",
    "NECK",
    "NO_PROFILE",
    "REGION_NAMES",
    "SECTION_TYPES",
    "SPINE_TYPES",
    "SPINE_TYPE_LETTERS",
    "UNDEFINED",
    "ProfileStatus",
    "Region",
    "SectionType",
    "TypeArgument",
]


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


def _name_of(names: Mapping[int, str] | Sequence[str], code: int) -> str:
    """The name of a code, from ``names`` (a mapping or a tuple by code), or ``type_<code>`` for a code that is not
    named."""
    code = int(code)
    if isinstance(names, Mapping):
        return names.get(code, f"type_{code}")
    return names[code] if 0 <= code < len(names) else f"type_{code}"


# The profiles of the arbors ---------------------------------------------------------------------------------------


class ProfileStatus(IntEnum):
    """The code of ``/morphology/detail/arbors/profile_status``: whether a sample has a cross-section profile."""

    #: A sample without a profile, NaN in ``profiles``, ``ellipses`` and ``perimeter`` (code 0).
    NO_PROFILE = 0
    #: A measured profile (code 1).
    MEASURED = 1
    #: A profile interpolated from its neighbours (code 2).
    INTERPOLATED = 2


#: A sample without a profile (:attr:`ProfileStatus.NO_PROFILE`).
NO_PROFILE = ProfileStatus.NO_PROFILE
#: A sample with a measured profile (:attr:`ProfileStatus.MEASURED`).
MEASURED = ProfileStatus.MEASURED
#: A sample with an interpolated profile (:attr:`ProfileStatus.INTERPOLATED`).
INTERPOLATED = ProfileStatus.INTERPOLATED


# The spines ----------------------------------------------------------------------------------------------------------


class Region(IntEnum):
    """The anatomical region of a spine, shared by the sections and the points of ``/spines/morphologies`` and by
    the regions of ``/spines/meshes``."""

    #: No region (code 0), the type of the placeholder of a spine without data.
    UNDEFINED = 0
    #: The base of the spine, on the dendrite (code 1).
    BASE = 1
    #: A neck (code 2). A branched spine has several.
    NECK = 2
    #: A head (code 3). A branched spine has several.
    HEAD = 3


#: The region of no type (:attr:`Region.UNDEFINED`).
UNDEFINED = Region.UNDEFINED
#: The base of a spine (:attr:`Region.BASE`).
BASE = Region.BASE
#: A neck of a spine (:attr:`Region.NECK`).
NECK = Region.NECK
#: A head of a spine (:attr:`Region.HEAD`).
HEAD = Region.HEAD

#: The names of the regions, by their code (``Region`` in lower case).
REGION_NAMES = tuple(member.name.lower() for member in Region)

#: The names of the spine types, by their code.
SPINE_TYPES = ("undefined", "mushroom", "thin", "branched", "stubby", "filopodium", "slender", "complex")
#: The letters of the spine types in ``/spines/properties/type``, by the code of the type.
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
