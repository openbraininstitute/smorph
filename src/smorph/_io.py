"""Opening the files: the ``smorph_version`` check, the groups of each file, and the files of one neuron checked
together (:func:`open_files`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from ._group import decode

#: The major version of the smorph format that this library reads.
SUPPORTED_MAJOR_VERSION = 1

#: The chunk cache of every open dataset. The spine datasets have chunks of 4 MB, larger than the
#: 1 MB default of HDF5, which would decompress a chunk again for every spine read from it.
CHUNK_CACHE_BYTES = 32 * 1024 * 1024
CHUNK_CACHE_SLOTS = 10007


#: The members that a group of the format must have, by group (the optional groups are checked when
#: they are present). Opening checks their presence only, and reads no data, so that a file without one
#: fails here with a ``FormatError`` that names it, not later with a ``KeyError`` on first access.
REQUIRED_MEMBERS = {
    # The group of the morphology is named after the neuron (the root attribute ``neuron``).
    "morphology/{neuron}": ("points", "structure"),
    "morphology/detail/soma": ("mesh/vertices", "mesh/triangles"),
    "morphology/detail/arbors": (
        "diameters",
        "profiles",
        "ellipses",
        "profile_status",
        "perimeter",
        "path_distances_from_section_start",
        "section_branch",
    ),
    "spines": (
        "properties",
        "attachment",
        "morphologies",
        "skeleton_reference_frames",
        "meshes",
        "properties/type",
        "properties/invalidity",
        "attachment/afferent_section_id",
        "attachment/afferent_section_pos",
        "attachment/afferent_segment_id",
        "attachment/afferent_segment_offset",
        "attachment/afferent_center_x",
        "attachment/afferent_center_y",
        "attachment/afferent_center_z",
        "attachment/afferent_surface_x",
        "attachment/afferent_surface_y",
        "attachment/afferent_surface_z",
        "attachment/rotation_quaternion",
        "morphologies/points",
        "morphologies/structure",
        "morphologies/regions",
        "morphologies/diameters",
        "morphologies/perimeters",
        "morphologies/tangents",
        "morphologies/ellipses",
        "morphologies/profiles",
        "morphologies/path_distances_from_section_start",
        "morphologies/flatnesses",
        "morphologies/path_distance_to_soma",
        "morphologies/euclidean_distance_to_soma",
        "skeleton_reference_frames/points",
        "skeleton_reference_frames/structure",
        "meshes/vertices",
        "meshes/triangles",
        "meshes/vertex_offsets",
        "meshes/triangle_offsets",
        "meshes/structure",
        "meshes/bounds/aabb",
        "meshes/bounds/obb/center",
        "meshes/bounds/obb/axes",
        "meshes/bounds/obb/extents",
        "meshes/bounds/obb/orientations",
    ),
}


class FormatError(ValueError):
    """A file is not of the expected format or version."""


#: The name of a group of ``/morphology`` that is not a neuron: a neuron with this name would be the group of the
#: details, ``/morphology/detail``.
RESERVED_NEURON_NAMES = ("detail",)


def check_neuron_name(neuron: Any, where: str) -> str | None:
    """The ``neuron`` attribute, which names the group ``/morphology/<neuron>``, checked: a string without ``/``
    (it would be a path of groups) that is not ``detail`` (the group of the details). ``None`` when it is absent.

    Raises:
        FormatError: The name is not a string, has a ``/``, or is reserved.
    """
    if neuron is None:
        return None
    if not isinstance(neuron, str):
        raise FormatError(f"[ {where} ] has a [ neuron ] attribute that is not a string: {neuron!r}.")
    if "/" in neuron:
        raise FormatError(f"[ {where} ] has the neuron name [ {neuron} ], which has a [ / ]: it names a group.")
    if neuron in RESERVED_NEURON_NAMES:
        raise FormatError(f"[ {where} ] has the neuron name [ {neuron} ], which is the group of the details.")
    return neuron


@dataclass(frozen=True)
class OpenedFile:
    """An open ``.morph``, ``.spines`` or ``.smorph`` file, with its version, the name of its neuron and
    its ``/morphology`` and ``/spines`` groups (``None`` when absent).
    """

    path: Path
    file: h5py.File
    #: The root attribute ``smorph_version``: ``(major, minor)``.
    version: tuple[int, ...]
    neuron: str | None
    morphology: h5py.Group | None
    spines: h5py.Group | None


def read_version(attributes: h5py.AttributeManager, where: str) -> tuple[int, ...]:
    """The ``smorph_version`` attribute, with the major version checked. It must be there."""
    if "smorph_version" not in attributes:
        raise FormatError(f"[ {where} ] has no [ smorph_version ] attribute.")
    stored = np.asarray(attributes["smorph_version"])
    if stored.dtype.kind not in "iu" or stored.shape != (2,):
        raise FormatError(
            f"[ {where} ] has the smorph_version {decode(attributes['smorph_version'])!r}, "
            "not two integers [ major, minor ]."
        )
    version = tuple(int(v) for v in stored)
    if version[0] != SUPPORTED_MAJOR_VERSION:
        raise FormatError(
            f"[ {where} ] has the smorph_version {version}; this library reads major version {SUPPORTED_MAJOR_VERSION}."
        )
    return version


def _group(file: h5py.File, name: str, where: str) -> h5py.Group | None:
    if name not in file:
        return None
    if not isinstance(file[name], h5py.Group):
        raise FormatError(f"[ {where} ] has [ /{name} ], and it is not a group.")
    return file[name]


def check_members(file: h5py.File, where: str, neuron: str | None) -> None:
    """Raises :class:`FormatError` when a group of the file lacks a member of :data:`REQUIRED_MEMBERS`, or when
    the file has the details of the arbors without the group of the morphology, ``/morphology/<neuron>``."""
    if "morphology/detail/arbors" in file:
        if not neuron:
            raise FormatError(
                f"[ {where} ] has [ /morphology ] and no [ neuron ] attribute, which names its morphology group."
            )
        if neuron not in file["morphology"]:
            raise FormatError(f"[ {where} ] has no [ /morphology/{neuron} ] group (named after its neuron).")
    for template, members in REQUIRED_MEMBERS.items():
        if "{neuron}" in template and not neuron:
            continue
        group = template.format(neuron=neuron)
        if group not in file:
            continue
        missing = [member for member in members if f"{group}/{member}" not in file]
        if missing:
            raise FormatError(f"[ {where} ] has [ /{group} ] without [ {', '.join(missing)} ].")


def open_file(path: str | Path) -> OpenedFile:
    """Opens a ``.morph``, ``.spines`` or ``.smorph`` file. The groups it has say what it holds."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"[ {path} ] does not exist.")
    try:
        file = h5py.File(path, "r", rdcc_nbytes=CHUNK_CACHE_BYTES, rdcc_nslots=CHUNK_CACHE_SLOTS)
    except OSError as error:
        raise FormatError(f"[ {path} ] is not an HDF5 file.") from error
    try:
        version = read_version(file.attrs, str(path))
        neuron = check_neuron_name(decode(file.attrs["neuron"]) if "neuron" in file.attrs else None, str(path))
        morphology = _group(file, "morphology", str(path))
        spines = _group(file, "spines", str(path))
        if morphology is None and spines is None:
            raise FormatError(f"[ {path} ] has neither a [ /morphology ] nor a [ /spines ] group.")
        check_members(file, str(path), neuron)
    except BaseException:
        file.close()
        raise
    return OpenedFile(path, file, version, neuron, morphology, spines)


def close_all(files: Sequence[OpenedFile]) -> None:
    """Closes the files that are still open."""
    for f in files:
        if f.file:
            f.file.close()


@dataclass(frozen=True)
class NeuronFiles:
    """The open files of one neuron, checked together: one neuron, one ``smorph_version``, and each of
    ``/morphology`` and ``/spines`` in one file at most.
    """

    files: tuple[OpenedFile, ...]
    #: The name of the neuron (the root attribute ``neuron``), which names the group ``/morphology/<neuron>``.
    name: str | None
    #: The root attribute ``smorph_version`` of the files: ``(major, minor)``; ``()`` without a file.
    version: tuple[int, ...]
    #: ``/morphology`` of the file that has it, or ``None``.
    morphology: h5py.Group | None
    #: ``/spines`` of the file that has it, or ``None``.
    spines: h5py.Group | None


def combine(files: Sequence[OpenedFile]) -> NeuronFiles:
    """The files of one neuron, checked together.

    Raises:
        FormatError: The files are of different neurons, have different smorph versions, or more than one has the
            morphology or the spines.
    """
    names = {f.neuron for f in files}
    if len(names) > 1:
        listed = ", ".join(f"{f.path} ({f.neuron})" for f in files)
        raise FormatError(f"The files are of different neurons: {listed}.")
    versions = {f.version for f in files}
    if len(versions) > 1:
        listed = ", ".join(f"{f.path} ({f.version})" for f in files)
        raise FormatError(f"The files have different smorph versions: {listed}.")
    morphology = [f for f in files if f.morphology is not None]
    spines = [f for f in files if f.spines is not None]
    for kind, found in (("morphology", morphology), ("spines", spines)):
        if len(found) > 1:
            raise FormatError(f"More than one file has the {kind}: {[str(f.path) for f in found]}.")
    return NeuronFiles(
        files=tuple(files),
        name=names.pop() if names else None,
        version=versions.pop() if versions else (),
        morphology=morphology[0].morphology if morphology else None,
        spines=spines[0].spines if spines else None,
    )


def open_files(targets: Sequence[tuple[Path, str | None]]) -> NeuronFiles:
    """Opens the files of one neuron and checks them together (:func:`combine`). A target is a path and the group
    that the file must hold alone (``"morphology"``, ``"spines"``), or ``None`` for a file of any content. On an
    error, the files opened so far are closed.

    Raises:
        FormatError: A file is not of the format, holds the wrong groups, or the files do not combine.
    """
    opened: list[OpenedFile] = []
    try:
        for path, expected in targets:
            f = open_file(path)
            opened.append(f)
            if expected is not None:
                other = "spines" if expected == "morphology" else "morphology"
                if getattr(f, expected) is None:
                    raise FormatError(f"[ {path} ] has no [ /{expected} ] group.")
                if getattr(f, other) is not None:
                    raise FormatError(f"[ {path} ] has a [ /{other} ] group: it is not a [ {expected} ] file.")
        return combine(opened)
    except BaseException:
        close_all(opened)
        raise
