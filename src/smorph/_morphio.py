"""The arbors, and the soma, as a MorphIO morphology.
MorphIO does not read the file: the morphology is built from the datasets (``points`` and ``structure`` of the arbors,
``points`` of the soma) with ``morphio.mut``, so that no dataset has to be uncompressed. MorphIO is imported here, the
first time a morphology is asked for, and not by ``import smorph``.
How the datasets map to MorphIO:
- The soma is the points of :class:`~smorph.Soma`: one point is a ``SOMA_SINGLE_POINT`` (with its diameter), and three
  or more are a ``SOMA_SIMPLE_CONTOUR``. Without a soma, the morphology has none. MorphIO takes no soma of two points.
- The section ``i`` of the arbors (row ``i`` of ``structure``) is the MorphIO section ``i``: the sections are stored
  depth-first, which is the numbering of an immutable MorphIO morphology (it numbers a mutable one in the order the
  sections are appended, which is the same). A root section (``parent == -1``) has no parent in MorphIO.
- The fourth column of ``points`` is the diameter of every point.
- MorphIO stores the points as float32, as the file does.
- MorphIO has only the points and the sections. The details of the samples (profiles, ellipses, the
  diameters) and the soma mesh stay on the smorph objects.
- MorphIO does not check the tree: :func:`smorph.validate` reports a section whose parent is not an earlier section
  or whose order is not depth-first (``arbors.sections``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._io import FormatError

if TYPE_CHECKING:
    import morphio
    import morphio.mut

    from ._arbors import Arbors
    from ._soma import Soma
__all__ = ["require_morphio", "to_morphio"]


def require_morphio() -> None:
    """Raises :class:`ImportError`, naming the extra to install, when MorphIO cannot be imported.
    MorphIO is an optional dependency (``pip install "smorph[morphio]"``): only the conversions to a MorphIO
    morphology import it.
    """
    try:
        import morphio
        import morphio.mut  # noqa: F401
    except ImportError as error:
        raise ImportError(
            "MorphIO is needed to build a MorphIO morphology and cannot be imported: "
            'install it with the extra, pip install "smorph[morphio]".'
        ) from error


def _set_soma(morphology: morphio.mut.Morphology, soma: Soma) -> None:
    import morphio

    points = np.asarray(soma.points, dtype=np.float32)
    count = len(points)
    if count != 1 and count < 3:
        raise FormatError(f"The soma has {count} points: MorphIO takes one point, or three or more.")
    morphology.soma.points = np.ascontiguousarray(points[:, :3])
    morphology.soma.diameters = np.ascontiguousarray(points[:, 3])
    morphology.soma.type = morphio.SomaType.SOMA_SINGLE_POINT if count == 1 else morphio.SomaType.SOMA_SIMPLE_CONTOUR


def to_morphio(
    arbors: Arbors, mutable: bool = False, soma: Soma | None = None
) -> morphio.Morphology | morphio.mut.Morphology:
    """The morphology of the arbors, and of the soma when it is given: immutable (``morphio.Morphology``) or, with
    ``mutable=True``, mutable (``morphio.mut.Morphology``).
    Raises:
        ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
        FormatError: The soma has two points, or none.
    """
    require_morphio()
    import morphio
    import morphio.mut

    morphology = morphio.mut.Morphology()
    if soma is not None:
        _set_soma(morphology, soma)
    points = np.asarray(arbors.points, dtype=np.float32)
    offsets, types, parents = arbors.section_offsets, arbors.section_types, arbors.section_parents
    stops = arbors.section_stops
    built: list[morphio.mut.Section] = []
    for number in range(len(offsets)):
        start, stop = int(offsets[number]), int(stops[number])
        level = morphio.PointLevel(
            np.ascontiguousarray(points[start:stop, :3]), np.ascontiguousarray(points[start:stop, 3])
        )
        kind = morphio.SectionType(int(types[number]))
        parent = int(parents[number])
        built.append(
            morphology.append_root_section(level, kind) if parent < 0 else built[parent].append_section(level, kind)
        )
    return morphology if mutable else morphio.Morphology(morphology)
