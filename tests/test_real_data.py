"""Checks on real files: ``<prefix>.morph``, ``<prefix>.spines`` or ``<prefix>.smorph`` files, searched recursively in
the directory ``SMORPH_TEST_DATA`` or, when it is not set, in ``data/`` at the root of the repository (not tracked: the
tests are skipped where there is no such directory, as in CI)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import smorph
from _checks import assert_the_attachment_is_on_the_arbors

ROOT = Path(os.environ.get("SMORPH_TEST_DATA") or Path(__file__).resolve().parents[1] / "data")
PATHS = sorted(p for ext in ("*.morph", "*.spines", "*.smorph") for p in ROOT.rglob(ext)) if ROOT.is_dir() else []

pytestmark = pytest.mark.skipif(
    not PATHS, reason=f"no .morph, .spines or .smorph file in {ROOT} (set SMORPH_TEST_DATA to a directory)"
)


def _the_morphio_morphology_is_that_of_the_arbors(neuron: smorph.Neuron) -> None:
    """The morphology that ``to_morphio`` builds has the sections of the arbors, with their numbers and their points."""
    morphology = neuron.to_morphio()
    assert len(morphology.sections) == len(neuron.arbors.sections)
    for section in neuron.arbors.sections:
        np.testing.assert_allclose(morphology.section(section.index).points, section.xyz, atol=1e-3)
    if neuron.soma is not None:
        assert len(morphology.soma.points) == neuron.soma.number_points


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.name)
def test_real_file(path: Path):
    with smorph.load(path) as n:
        assert smorph.validate(n) == []
        if n.spines is not None:
            for spine in n.spines.filter(has_mesh=True)[:20]:
                mesh = spine.mesh
                assert mesh.triangles.max() < mesh.number_vertices
                # The regions cut the triangles of the spine: every triangle is in one.
                assert sum(r.number_triangles for r in mesh.regions) == mesh.number_triangles
            assert len(n.spines.to_morphio().root_sections) == sum(s.has_profiles for s in n.spines)
        if n.arbors is not None:
            arbors = n.arbors
            _the_morphio_morphology_is_that_of_the_arbors(n)
            # The samples of the sections are all the samples.
            assert sum(s.number_samples for s in arbors.sections) == arbors.number_samples
            assert len(arbors.sections) == arbors.number_sections


#: The directories and prefixes that have both the ``.morph`` and the ``.spines`` file of a neuron.
PAIRS = sorted(
    {(p.parent, p.stem) for p in PATHS if p.suffix == ".morph" and p.with_suffix(".spines").exists()},
    key=lambda pair: str(pair[0] / pair[1]),
)


@pytest.mark.parametrize(("directory", "prefix"), PAIRS, ids=lambda x: x.name if isinstance(x, Path) else x)
def test_real_neuron_from_its_two_files(directory: Path, prefix: str):
    """Across the two files, which no check of one component sees: a spine is attached to a segment of a section
    of the arbors, where its ``afferent_*`` say."""
    with smorph.load_prefix(directory, prefix) as n:
        assert n.arbors is not None and n.spines is not None
        assert_the_attachment_is_on_the_arbors(n)
