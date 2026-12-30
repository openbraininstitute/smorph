"""Readers for skeletonized neuron morphologies with dendritic spines: access to what the ``.smorph``,
``.morph`` and ``.spines`` files store, as it is stored.

>>> import smorph
>>> with smorph.load("neuron.smorph") as neuron:
...     neuron.soma.vertices, neuron.sections[0].diameters, neuron.spines[12].mesh

Analyses, plots and 3D views belong to packages that extend these classes (see ``Neuron``).
"""

from ._arbors import ELLIPSE_COLUMNS, Arbors
from ._io import SUPPORTED_MAJOR_VERSION, FormatError
from ._neuron import Neuron, load, load_directory, load_prefix
from ._section import Section
from ._sections import Sections
from ._soma import Soma
from ._spines import (
    MeshRegion,
    ProfileSection,
    SkeletonReferenceFrameSection,
    Spine,
    SpineMesh,
    SpineMeshes,
    SpineMorphologies,
    SpineMorphology,
    Spines,
    SpineSkeletonReferenceFrame,
    SpineSkeletonReferenceFrames,
    rotation_matrix,
)
from ._validation import Issue, ValidationError, validate
from ._version import __version__
from .types import (
    ARBOR_TYPES,
    BASE,
    DENDRITES,
    HEAD,
    INTERPOLATED,
    INVALIDITY_NAMES,
    MEASURED,
    NECK,
    NO_PROFILE,
    REGION_NAMES,
    SECTION_TYPES,
    SPINE_TYPE_LETTERS,
    SPINE_TYPES,
    UNDEFINED,
    ProfileStatus,
    Region,
    SectionType,
    TypeArgument,
)

__all__ = [
    "ARBOR_TYPES",
    "BASE",
    "DENDRITES",
    "ELLIPSE_COLUMNS",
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
    "SUPPORTED_MAJOR_VERSION",
    "UNDEFINED",
    "Arbors",
    "FormatError",
    "Issue",
    "MeshRegion",
    "Neuron",
    "ProfileSection",
    "ProfileStatus",
    "Region",
    "Section",
    "SectionType",
    "Sections",
    "SkeletonReferenceFrameSection",
    "Soma",
    "Spine",
    "SpineMesh",
    "SpineMeshes",
    "SpineMorphologies",
    "SpineMorphology",
    "SpineSkeletonReferenceFrame",
    "SpineSkeletonReferenceFrames",
    "Spines",
    "TypeArgument",
    "ValidationError",
    "__version__",
    "load",
    "load_directory",
    "load_prefix",
    "rotation_matrix",
    "validate",
]
