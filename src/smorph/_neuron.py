"""The neuron: the soma, the arbors (and their sections) and the spines, from a ``.smorph`` file or from its parts."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING

from ._arbors import Arbors
from ._group import Group
from ._io import FormatError, OpenedFile, open_file
from ._sections import Sections
from ._soma import Soma
from ._spines import Spines

if TYPE_CHECKING:
    from collections.abc import Iterable

    import morphio
    import morphio.mut


class Neuron:
    """A skeletonized neuron.

    The files stay open, and a dataset is read the first time it is used. Use the neuron as a
    context manager, or call :meth:`close`; :meth:`load_all` reads everything and closes the files.

    The classes of the components are class attributes, so that a package that extends the readers (with
    analyses, plots or views) makes the neuron build its subclasses: it subclasses :class:`Neuron`, sets
    :attr:`soma_class`, :attr:`arbors_class` and :attr:`spines_class`, and gives its class to
    :func:`load` (``neuron_class=``).
    """

    #: The class of :attr:`soma`.
    soma_class: type[Soma] = Soma
    #: The class of :attr:`arbors`.
    arbors_class: type[Arbors] = Arbors
    #: The class of :attr:`spines`.
    spines_class: type[Spines] = Spines

    def __init__(self, files: list[OpenedFile]):
        self._files = files
        names = {f.neuron for f in files}
        if len(names) > 1:
            listed = ", ".join(f"{f.path} ({f.neuron})" for f in files)
            raise FormatError(f"The files are of different neurons: {listed}.")
        #: The name of the neuron (the prefix of the run).
        self.name: str | None = names.pop() if names else None

        versions = {f.version for f in files}
        if len(versions) > 1:
            listed = ", ".join(f"{f.path} ({f.version})" for f in files)
            raise FormatError(f"The files have different smorph versions: {listed}.")
        #: The version of the smorph format of the files, ``(major, minor)``.
        self.smorph_version: tuple[int, ...] = versions.pop() if versions else ()
        morphology = [f for f in files if f.morphology is not None]
        spines = [f for f in files if f.spines is not None]
        for kind, found in (("morphology", morphology), ("spines", spines)):
            if len(found) > 1:
                raise FormatError(f"More than one file has the {kind}: {[str(f.path) for f in found]}.")
        morphology_group = morphology[0].morphology if morphology else None
        #: The name of the group of the morphology, ``/morphology/<neuron>``: the neuron of its file.
        self._morphology_name: str | None = morphology[0].neuron if morphology else None
        spines_group = spines[0].spines if spines else None
        self._morphology_group = Group(morphology_group) if morphology_group is not None else None
        self._spines_group = Group(spines_group) if spines_group is not None else None
        # Known while the files are open, so that it holds after load_all() closes them.
        group = self._morphology_group
        name = self._morphology_name
        self._has_soma = group is not None and bool(name) and f"{name}/soma" in group
        self._has_soma_mesh = group is not None and "detail/soma" in group
        self._has_arbors = group is not None and bool(name) and f"{name}/arbors" in group and "detail/arbors" in group

    def __repr__(self) -> str:
        parts = [
            name
            for name, value in (("soma", self.has_soma), ("arbors", self.has_arbors), ("spines", self.has_spines))
            if value
        ]
        return f"Neuron({self.name!r}, {', '.join(parts) or 'empty'})"

    # Files ---------------------------------------------------------------------------

    @property
    def paths(self) -> list[Path]:
        """The ``.smorph``, ``.morph`` and ``.spines`` files the neuron was read from."""
        return [f.path for f in self._files]

    # Components -----------------------------------------------------------------------------------

    @property
    def has_soma(self) -> bool:
        """Whether the files have a soma (``/morphology/<neuron>/soma``)."""
        return self._has_soma

    @property
    def has_arbors(self) -> bool:
        """Whether the files have arbors (``/morphology/<neuron>/arbors`` and ``/morphology/detail/arbors``)."""
        return self._has_arbors

    @property
    def has_spines(self) -> bool:
        """Whether the files have spines (``/spines``)."""
        return self._spines_group is not None

    @cached_property
    def soma(self) -> Soma | None:
        """``/morphology/<neuron>/soma`` and, when the files have it, the mesh ``/morphology/detail/soma``, or ``None``
        (no morphology, or no soma)."""
        if self._morphology_group is None or self._morphology_name is None or not self.has_soma:
            return None
        mesh = self._morphology_group.child("detail/soma") if self._has_soma_mesh else None
        return self.soma_class(self._morphology_group.child(f"{self._morphology_name}/soma"), mesh)

    @cached_property
    def arbors(self) -> Arbors | None:
        """``/morphology/<neuron>/arbors`` and ``/morphology/detail/arbors``, or ``None`` when the neuron was read
        without its morphology."""
        if self._morphology_group is None or self._morphology_name is None or not self.has_arbors:
            return None
        return self.arbors_class(
            self._morphology_group.child(f"{self._morphology_name}/arbors"),
            self._morphology_group.child("detail/arbors"),
        )

    @property
    def sections(self) -> Sections | None:
        """The sections of the arbors (:attr:`Arbors.sections <smorph.Arbors.sections>`), or ``None`` when the
        neuron has no arbors."""
        return None if self.arbors is None else self.arbors.sections

    def to_morphio(self, mutable: bool = False) -> morphio.Morphology | morphio.mut.Morphology | None:
        """The neuron as a MorphIO morphology, or ``None`` when it has no arbors: its soma (the points of
        :attr:`soma`, when it has one) and its arbors (:meth:`Arbors.to_morphio <smorph.Arbors.to_morphio>`).
        Raises:
            FormatError: The soma has two points, or fewer than one: MorphIO takes one point or three or more.
        """
        return None if self.arbors is None else self.arbors.to_morphio(mutable, soma=self.soma)

    def write_morphio_morphology(self, prefix: str | Path, formats: Iterable[str] | None = None) -> list[Path]:
        """Writes the neuron (its soma and its arbors) as MorphIO files ``<prefix>.h5``, ``<prefix>.swc`` and
        ``<prefix>.asc``, or the ``formats`` asked for (``"h5"``, ``"swc"``, ``"asc"``), and returns their paths.

        Without ``formats``, every format MorphIO can write for the neuron is written: a single-point soma is
        written as SWC only, as HDF5 and ASC need a contour. SWC is written without unifurcations, which MorphIO
        does not write.

        Raises:
            ImportError: MorphIO is not installed (``pip install "smorph[morphio]"``).
            ValueError: The neuron has no arbors, or a format is not one MorphIO writes.
            FormatError: The soma has two points, or MorphIO cannot write a format asked for with this soma.
        """
        if self.arbors is None:
            raise ValueError("The neuron has no arbors: there is no morphology to write.")
        return self.arbors.write_morphio_morphology(prefix, formats, soma=self.soma)

    @cached_property
    def spines(self) -> Spines | None:
        """``/spines``, or ``None`` when the neuron has no spines (or they were not read)."""
        if self._spines_group is None:
            return None
        return self.spines_class(self._spines_group)

    # Lifetime -------------------------------------------------------------------------------------

    @property
    def closed(self) -> bool:
        """Whether every file of the neuron is closed."""
        return all(not f.file for f in self._files)

    def load_all(self) -> Neuron:
        """Reads every dataset of the soma, the arbors and the spines, then closes the files."""
        if self.soma is not None:
            self.soma.preload()
        if self.spines is not None:
            self.spines._group.preload()
        if self.arbors is not None:
            self.arbors.preload()
        self.close()
        return self

    def close(self) -> None:
        """Closes the files. The arrays already read stay available."""
        for f in self._files:
            if f.file:
                f.file.close()

    def __enter__(self) -> Neuron:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()


def _open_all(paths: list[tuple[Path, str | None]]) -> list[OpenedFile]:
    opened: list[OpenedFile] = []
    try:
        for path, expected in paths:
            f = open_file(path)
            opened.append(f)
            if expected is not None:
                other = "spines" if expected == "morphology" else "morphology"
                if getattr(f, expected) is None:
                    raise FormatError(f"[ {path} ] has no [ /{expected} ] group.")
                if getattr(f, other) is not None:
                    raise FormatError(f"[ {path} ] has a [ /{other} ] group: it is not a [ {expected} ] file.")
    except BaseException:
        for f in opened:
            f.file.close()
        raise
    return opened


def _finish(files: list[OpenedFile], neuron_class: type[Neuron], validate: bool) -> Neuron:
    try:
        neuron = neuron_class(files)
        if validate:
            from ._validation import check

            check(neuron)
    except BaseException:
        for f in files:
            f.file.close()
        raise
    return neuron


def load(
    path: str | Path | None = None,
    *,
    morph: str | Path | None = None,
    spines: str | Path | None = None,
    validate: bool = False,
    neuron_class: type[Neuron] = Neuron,
) -> Neuron:
    """Opens a neuron.

    ``load(path)`` reads a ``.smorph``, ``.morph`` or ``.spines`` file, which must have the root
    attribute ``smorph_version`` (the groups it has say what it holds, not its extension).
    ``load(morph=..., spines=...)`` reads the two parts from their own files; either may be omitted. With
    ``validate=True``, every invariant of the formats is checked and a :class:`~smorph.ValidationError` is raised
    on a failure.

    ``neuron_class`` is the class of the neuron: a subclass of :class:`Neuron` that builds its own
    components (see :class:`Neuron`).
    """
    if path is not None and (morph is not None or spines is not None):
        raise TypeError("Give either a path, or morph= and/or spines=, not both.")
    targets: list[tuple[Path, str | None]]
    if path is not None:
        targets = [(Path(path), None)]
    else:
        targets = [(Path(p), fmt) for p, fmt in ((morph, "morphology"), (spines, "spines")) if p is not None]
    if not targets:
        raise TypeError("Give a path, or morph= and/or spines=.")
    return _finish(_open_all(targets), neuron_class, validate)


def load_prefix(
    directory: str | Path, prefix: str, *, validate: bool = False, neuron_class: type[Neuron] = Neuron
) -> Neuron:
    """Opens ``<directory>/<prefix>.smorph`` when it exists, else ``<prefix>.morph`` and
    ``<prefix>.spines`` (whichever exist). ``validate`` and ``neuron_class`` are those of :func:`load`."""
    directory = Path(directory)
    container = directory / f"{prefix}.smorph"
    if container.is_file():
        return load(container, validate=validate, neuron_class=neuron_class)
    morph, spines = directory / f"{prefix}.morph", directory / f"{prefix}.spines"
    if not morph.is_file() and not spines.is_file():
        raise FileNotFoundError(
            f"No [ {prefix}.smorph ], [ {prefix}.morph ] or [ {prefix}.spines ] in [ {directory} ]."
        )
    return load(
        morph=morph if morph.is_file() else None,
        spines=spines if spines.is_file() else None,
        validate=validate,
        neuron_class=neuron_class,
    )


def load_directory(directory: str | Path, *, validate: bool = False, neuron_class: type[Neuron] = Neuron) -> Neuron:
    """Opens the neuron of a directory named after it: the files of ``<directory>/<name>.*``, with ``<name>`` the
    name of the directory (``neurons/864691134886335738/`` holds ``864691134886335738.morph`` and
    ``864691134886335738.spines``).

    It reads ``<name>.smorph`` when it exists, else ``<name>.morph`` and ``<name>.spines`` (whichever exist): see
    :func:`load_prefix`, which it calls with the name of the directory. ``validate`` and ``neuron_class`` are those
    of :func:`load`.

    Raises:
        NotADirectoryError: ``directory`` is not a directory.
        FileNotFoundError: The directory has none of the three files.
    """
    path = Path(directory)
    if not path.is_dir():
        raise NotADirectoryError(f"[ {path} ] is not a directory.")
    # ``resolve`` gives the name of ``.``, ``..`` and of a path with a trailing separator.
    return load_prefix(path, path.resolve().name, validate=validate, neuron_class=neuron_class)
