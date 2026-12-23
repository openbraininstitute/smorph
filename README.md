# smorph
[![Documentation Status](https://readthedocs.org/projects/smorph/badge/?version=latest)](https://smorph.readthedocs.io/)

A minimal Python library to read skeletonized neuron morphologies with dendritic spines:
`<prefix>.morph` (the soma and the arbors), `<prefix>.spines` (the spines) and `<prefix>.smorph`
(both in one file). It reads `smorph_version` 1.x of the format.

**smorph reads the files, and nothing else.** It gives access to what they store, as they store it, and
needs NumPy and h5py to read the files. MorphIO is optional (`pip install "smorph[morphio]"`): it builds the neuron (soma and arbors) and the spines as a MorphIO morphology (`neuron.to_morphio()`), which raises an `ImportError` that names the extra when MorphIO is missing. Analyses, plots and 3D views belong to packages that open the files with smorph
and extend its classes.

```bash
pip install git+https://github.com/openbraininstitute/smorph.git
pip install "smorph[morphio] @ git+https://github.com/openbraininstitute/smorph.git"   # with to_morphio()
pip install -e ".[dev]"                             # development, from a clone: tox (see "Checks")
```

```python
import smorph

with smorph.load("neuron.smorph") as neuron:  # or load(morph="n.morph", spines="n.spines"),
    # or load_directory("864691134886335738/"): the files named after the directory, whichever exist
    soma = neuron.soma
    soma.points, soma.vertices, soma.triangles  # the points MorphIO takes as the soma, and the mesh
    arbors = neuron.arbors
    arbors.points, arbors.diameters, arbors.profiles, arbors.ellipses  # row i of each is the sample i
    section = arbors.sections[0]  # numbered as MorphIO numbers them: sections[i] is section(i)
    section.type_name, section.children, section.diameters
    arbors.sections.of_type(smorph.SectionType.BASAL_DENDRITE)
    spine = neuron.spines[12]
    spine.type, spine.valid, spine.length, spine.aabb
    if spine.afferent_section_id >= 1:  # -1 for a spine that is not on the morphology; the ids are those of SONATA
        neuron.sections[spine.afferent_section_id - 1], spine.afferent_section_pos
    spine.mesh.regions_of("head")  # the head regions of its mesh: a branched spine has several
    spine.morphology.diameter, spine.skeleton_reference_frame.xyz
    spine.to_neuron_frame(spine.mesh.vertices)  # from the frame of the spine to that of the neuron
    neuron.spines.filter(type="mushroom", valid=True)
    neuron.spines.to_morphio(frame="neuron")  # the profile morphologies of the spines, as a MorphIO morphology
    smorph.validate(neuron)  # [] when every invariant holds
```

The data are read lazily; `neuron.load_all()` reads everything and closes the files.

To extend the readers, subclass them and set the class attributes through which smorph
builds the components (`Neuron.soma_class`, `arbors_class`, `spines_class`, `Arbors.section_class`,
`Spines.spine_class`), then open the files with `smorph.load(..., neuron_class=YourNeuron)`.

## Documentation
<https://smorph.readthedocs.io/>: the overview of the file format and the API reference, with one version per release
(`stable` is the latest release). The documentation is built with Sphinx and the
[OBI theme](https://github.com/openbraininstitute/obi-sphinx-theme) from [docs/](docs); the API reference comes
from the docstrings, and the generated pages are not committed. To build it locally:
```bash
pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html     # then open docs/_build/html/index.html
tox -e docs                                        # the strict build of CI: a warning is an error
```
## Checks

Every check runs through [tox](tox.ini), and CI runs the same environments. The tools are not pinned: a new
environment installs their latest release, so recreate the local ones (`tox -r`) to check with what CI uses.

```bash
pip install -e ".[dev]"                   # tox and tox-uv
tox                                       # everything: py312, py313, lint, check-packaging, docs
tox -e py312                              # the tests on one Python (pytest arguments after --)
tox -e lint                               # ruff format --check, ruff check, lint-imports, ty check
tox -e format                             # formats the code and fixes what ruff can fix
tox -e check-packaging                    # builds the wheel and the sdist, and runs twine check on them
tox -e docs                               # builds the documentation, warnings as errors (needs the network)
tox -e py312 -- tests/test_real_data.py                                   # on the real files of data/ (not tracked)
SMORPH_TEST_DATA=/path/to/files tox -e py312 -- tests/test_real_data.py    # or on the files of another directory
```

## License

Apache-2.0: see [LICENSE](LICENSE). Copyright 2026 Open Brain Institute.

## Version

The version is the git tag of the release. `pyproject.toml` builds the package with hatch-vcs, which reads the
latest tag (`v0.1.0` gives `0.1.0`), and `smorph.__version__` reads the version of the installed package. To
release, push a tag: `git tag v0.1.1 && git push origin v0.1.1`. Between tags the version is a development one
(`0.1.1.dev3+g1a2b3c4`). In an editable install, reinstall to update it.
