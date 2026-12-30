"""The neuron: the soma, the arbors (and their sections) and the spines, from a ``.smorph`` file or from its parts."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING

from ._arbors import Arbors
from ._group import Group
from ._io import NeuronFiles, close_all, open_files
from ._sections import Sections
from ._soma import Soma
from ._spines import Spines

if TYPE_CHECKING:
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

    def __init__(self, files: NeuronFiles):
        self._files = files.files
        #: The name of the neuron (the prefix of the run).
        self.name: str | None = files.name
        #: The version of the smorph format of the files, ``(major, minor)``.
        self.smorph_version: tuple[int, ...] = files.version
        self._morphology_group = Group(files.morphology) if files.morphology is not None else None
        self._spines_group = Group(files.spines) if files.spines is not None else None
        # Known while the files are open, so that it holds after load_all() closes them.
        group = self._morphology_group
        self._has_soma = group is not None and "detail/soma" in group
        name = self.name
        self._has_arbors = group is not None and bool(name) and name in group and "detail/arbors" in group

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
        """Whether the files have a soma mesh (``/morphology/detail/soma``)."""
        return self._has_soma

    @property
    def has_arbors(self) -> bool:
        """Whether the files have arbors (``/morphology/<neuron>`` and ``/morphology/detail/arbors``)."""
        return self._has_arbors

    @property
    def has_spines(self) -> bool:
        """Whether the files have spines (``/spines``)."""
        return self._spines_group is not None

    @cached_property
    def soma(self) -> Soma | None:
        """``/morphology/detail/soma``, or ``None`` (no morphology, or no soma mesh)."""
        if self._morphology_group is None or not self.has_soma:
            return None
        return self.soma_class(self._morphology_group.child("detail/soma"))

    @cached_property
    def arbors(self) -> Arbors | None:
        """``/morphology/<neuron>`` and ``/morphology/detail/arbors``, or ``None`` when the neuron was read
        without its morphology."""
        if self._morphology_group is None or self.name is None or not self.has_arbors:
            return None
        return self.arbors_class(self._morphology_group.child(self.name), self._morphology_group.child("detail/arbors"))

    @property
    def sections(self) -> Sections | None:
        """The sections of the arbors (:attr:`Arbors.sections <smorph.Arbors.sections>`), or ``None`` when the
        neuron has no arbors."""
        return None if self.arbors is None else self.arbors.sections

    def to_morphio(self, mutable: bool = False) -> morphio.Morphology | morphio.mut.Morphology | None:
        """The arbors as a MorphIO morphology (:meth:`Arbors.to_morphio <smorph.Arbors.to_morphio>`), or ``None``
        when the neuron has no arbors. MorphIO reads the group ``/morphology/<neuron>`` of the file."""
        return None if self.arbors is None else self.arbors.to_morphio(mutable)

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
        for component in (self.soma, self.spines):
            if component is not None:
                component._group.preload()
        if self.arbors is not None:
            self.arbors.preload()
        self.close()
        return self

    def close(self) -> None:
        """Closes the files. The arrays already read stay available."""
        close_all(self._files)

    def __enter__(self) -> Neuron:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()


def _finish(files: NeuronFiles, neuron_class: type[Neuron], validate: bool) -> Neuron:
    try:
        neuron = neuron_class(files)
        if validate:
            from ._validation import check

            check(neuron)
    except BaseException:
        close_all(files.files)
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
    return _finish(open_files(targets), neuron_class, validate)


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
