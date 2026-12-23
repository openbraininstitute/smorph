from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest

import smorph
from smorph import ValidationError


def test_valid_files(neuron):
    assert smorph.validate(neuron) == []


def test_validate_on_load(files):
    smorph.load(files["smorph"], validate=True).close()


def _corrupt(path: Path, change: Callable[[h5py.File], None]) -> Path:
    with h5py.File(path, "a") as f:
        change(f)
    return path


def _replace(f: h5py.File, name: str, data: np.ndarray) -> None:
    del f[name]
    f[name] = data


CASES = {
    "triangle outside its spine": (
        "spines",
        lambda f: _replace(
            f,
            "spines/meshes/triangles",
            np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [0, 2, 4], [0, 1, 2], [1, 2, 9]], dtype=np.int32),
        ),
        "A triangle refers to a vertex outside its spine",
    ),
    "offsets not ending at the totals": (
        "spines",
        lambda f: _replace(f, "spines/meshes/vertex_offsets", np.array([0, 5, 5, 8], dtype=np.int64)),
        "meshes/vertex_offsets ends at",
    ),
    "an unknown type letter": (
        "spines",
        lambda f: _replace(f, "spines/properties/type", np.array([b"m", b"q", b"s"], dtype="S1")),
        "is not one of the letters",
    ),
    "a region that is not the type of its section": (
        "spines",
        lambda f: f["spines/morphologies/regions"].__setitem__(1, 3),
        "The region of a point is not the type of its section",
    ),
    "a region that is not a region": (
        "spines",
        lambda f: f["spines/morphologies/regions"].__setitem__(0, 7),
        "is not 0, 1, 2 or 3",
    ),
    "a mesh region of an unknown type": (
        "spines",
        lambda f: f["spines/meshes/structure"].__setitem__((1, 1), 9),
        "A type of a region of meshes is not 0, 1, 2 or 3",
    ),
    "a section of type 0 that is not alone": (
        "spines",
        lambda f: f["spines/morphologies/structure"].__setitem__((1, 1), 0),
        "is not the only section of its spine",
    ),
    "a negative diameter": (
        "spines",
        lambda f: f["spines/morphologies/diameters"].__setitem__((0, 0), -1.0),
        "A diameter is negative",
    ),
    "a mean diameter above the maximum of a profile": (
        "spines",
        lambda f: f["spines/morphologies/diameters"].__setitem__((0, 2), 50.0),
        "minimum <= mean <= maximum",
    ),
    "a spine without its root section": (
        "spines",
        lambda f: f["spines/skeleton_reference_frames/structure"].__setitem__((1, 1), 0),
        "2 root sections, not number_spines = 3",
    ),
    "a parent that is not an earlier section": (
        "spines",
        lambda f: f["spines/morphologies/structure"].__setitem__((1, 2), 1),
        "not an earlier section of its spine",
    ),
    "a profile morphology whose data does not start at row 0": (
        "spines",
        lambda f: f["spines/morphologies/structure"].__setitem__((0, 0), 1),
        "morphologies: the first root section does not start at row 0",
    ),
    "a skeleton reference frame whose data does not start at row 0": (
        "spines",
        lambda f: f["spines/skeleton_reference_frames/structure"].__setitem__((0, 0), 1),
        "skeleton_reference_frames: the first root section does not start at row 0",
    ),
    "a root region that does not start at the first triangle": (
        "spines",
        lambda f: f["spines/meshes/structure"].__setitem__((0, 0), 1),
        "the face offset of a root region is not 0",
    ),
    "a face offset after the triangles of its spine": (
        "spines",
        lambda f: f["spines/meshes/structure"].__setitem__((1, 0), 9),
        "an offset is outside the triangles of its spine",
    ),
    "a spine without a triangle that has a region of a type": (
        "spines",
        lambda f: f["spines/meshes/structure"].__setitem__((2, 1), 3),
        "The region of a spine without a triangle is not of type 0",
    ),
    "a path distance without an attachment": (
        "spines",
        lambda f: f["spines/morphologies/path_distance_to_soma"].__setitem__(1, 2.0),
        "path_distance_to_soma is not NaN exactly",
    ),
    "a section id without its segment id": (
        "spines",
        lambda f: f["spines/attachment/afferent_segment_id"].__setitem__(0, -1),
        "are not -1 together",
    ),
    "a position that is NaN for a spine on the morphology": (
        "spines",
        lambda f: f["spines/attachment/afferent_section_pos"].__setitem__(0, np.nan),
        "afferent_section_pos is not NaN exactly",
    ),
    "a surface point that is NaN": (
        "spines",
        lambda f: f["spines/attachment/afferent_surface_z"].__setitem__(1, np.nan),
        "afferent_surface_z is NaN",
    ),
    "a position outside the section": (
        "spines",
        lambda f: f["spines/attachment/afferent_section_pos"].__setitem__(0, 1.5),
        "afferent_section_pos is not in [0, 1]",
    ),
    "a negative offset in the segment": (
        "spines",
        lambda f: f["spines/attachment/afferent_segment_offset"].__setitem__(0, -0.1),
        "afferent_segment_offset is negative",
    ),
    "an attachment to a section that is not in the morphology": (
        "smorph",
        lambda f: f["spines/attachment/afferent_section_id"].__setitem__(0, 9),
        "is not the number of a section of the morphology plus one",
    ),
    "an attachment to a segment that is not in the section": (
        "smorph",
        lambda f: f["spines/attachment/afferent_segment_id"].__setitem__(0, 3),
        "is not below the number of samples of its section minus one",
    ),
    "boxes that are not NaN together": (
        "spines",
        lambda f: f["spines/meshes/bounds/obb/center"].__setitem__((0, 0), np.nan),
        "not NaN together",
    ),
    "orientations that are not the rotated axes": (
        "spines",
        lambda f: f["spines/meshes/bounds/obb/orientations"].__setitem__((0, 0, 0), 1.0),
        "orientations are not the axes in the neuron frame",
    ),
    "NaN profile on a measured sample": (
        "morph",
        lambda f: f["morphology/detail/arbors/profiles"].__setitem__((4, 0, 0), np.nan),
        "A sample with a profile has NaN in profiles",
    ),
    "parent after its child": (
        "morph",
        lambda f: f["morphology/cell/arbors/structure"].__setitem__((1, 2), 2),
        "parent that is not -1 or an earlier section",
    ),
    "a root with the parent 0, as the soma row of a morphology file": (
        "morph",
        lambda f: f["morphology/cell/arbors/structure"].__setitem__((0, 2), 0),
        "parent that is not -1 or an earlier section",
    ),
    "a first section that does not start at the first sample": (
        "morph",
        lambda f: f["morphology/cell/arbors/structure"].__setitem__((0, 0), 1),
        "The first section starts at the sample 1, not 0",
    ),
    "a soma of two points": (
        "morph",
        lambda f: _replace(f, "morphology/cell/soma/points", np.zeros((2, 4), dtype=np.float32)),
        "The soma has 2 points: MorphIO takes one point, or three or more",
    ),
    "a soma point that is NaN": (
        "morph",
        lambda f: f["morphology/cell/soma/points"].__setitem__((0, 0), np.nan),
        "The points of the soma have a NaN or an infinite value",
    ),
    "a section without the type of its arbor": (
        "morph",
        lambda f: f["morphology/cell/arbors/structure"].__setitem__((1, 1), 4),
        "1 sections do not have the type of their arbor",
    ),
    "a section with the soma type": (
        "morph",
        lambda f: f["morphology/cell/arbors/structure"].__setitem__((2, 1), 1),
        "A section type is not 0, 2, 3 or 4",
    ),
    "a diameter that is not the node diameter": (
        "morph",
        lambda f: f["morphology/cell/arbors/points"].__setitem__((0, 3), 0.9),
        "diameter in points that is not its node diameter",
    ),
    "a mean diameter above the maximum": (
        "morph",
        lambda f: f["morphology/detail/arbors/diameters"].__setitem__((1, 2), 50.0),
        "mean diameter above its maximum",
    ),
    "a NaN diameter": (
        "morph",
        lambda f: f["morphology/detail/arbors/diameters"].__setitem__((0, 1), np.nan),
        "diameters or the path distances have NaN",
    ),
    "soma triangle": (
        "morph",
        lambda f: f["morphology/detail/soma/mesh/triangles"].__setitem__((0, 0), 7),
        "missing vertex",
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_invalid_files(files, case):
    part, change, message = CASES[case]
    path = _corrupt(files[part], change)
    with smorph.load(path) as n:
        issues = smorph.validate(n)
    assert any(message in str(issue) for issue in issues), issues
    with pytest.raises(ValidationError, match=re.escape(message)):
        smorph.load(path, validate=True)


def test_every_failure_is_reported_not_only_the_first_stage(files):
    path = _corrupt(
        files["smorph"],
        lambda f: (
            f["spines/morphologies/path_distance_to_soma"].__setitem__(1, 2.0),  # attachment
            f["spines/meshes/bounds/obb/center"].__setitem__((0, 0), np.nan),  # boxes
            f["spines/morphologies/regions"].__setitem__(1, 3),  # regions
            f["spines/morphologies/diameters"].__setitem__((0, 0), -1.0),  # diameters
        ),
    )
    assert _invariants(path) == {"spines.regions", "spines.diameters", "spines.boxes", "spines.attachment"}


def test_a_failure_in_the_rows_skips_only_the_stages_that_need_them(files):
    path = _corrupt(
        files["spines"],
        lambda f: (
            _replace(f, "spines/properties/type", np.array([b"m", b"q", b"s"], dtype="S1")),  # rows
            f["spines/morphologies/diameters"].__setitem__((0, 0), -1.0),
        ),
    )
    assert _invariants(path) == {"spines.rows", "spines.diameters"}


def _invariants(path: Path) -> set[str | None]:
    with smorph.load(path) as n:
        return {issue.invariant for issue in smorph.validate(n)}


def test_a_failure_in_the_rows_of_the_arbors_does_not_hide_the_others(files):
    path = _corrupt(
        files["morph"],
        lambda f: (
            _replace(f, "morphology/detail/arbors/perimeter", f["morphology/detail/arbors/perimeter"][:-1]),  # rows
            f["morphology/cell/arbors/structure"].__setitem__((1, 2), 2),  # sections
            f["morphology/cell/soma/points"].__setitem__((0, 0), np.nan),  # soma points
            f["morphology/detail/arbors/profiles"].__setitem__((4, 0, 0), np.nan),  # profiles
            f["morphology/detail/arbors/diameters"].__setitem__((1, 2), 50.0),  # diameters
        ),
    )
    assert _invariants(path) == {
        "arbors.rows",
        "arbors.sections",
        "soma.points",
        "arbors.profiles",
        "arbors.diameters",
    }


def test_a_dataset_without_its_rows_skips_only_the_checks_that_read_it(files):
    # profiles has too few rows: the profile checks of ``profiles`` are skipped, but not those of the ellipses
    # and the diameters.
    path = _corrupt(
        files["morph"],
        lambda f: (
            _replace(f, "morphology/detail/arbors/profiles", f["morphology/detail/arbors/profiles"][:-1]),
            f["morphology/detail/arbors/ellipses"].__setitem__((4, 0), np.nan),  # a sample with a profile
            f["morphology/detail/arbors/diameters"].__setitem__((1, 2), 50.0),
        ),
    )
    with smorph.load(path) as n:
        issues = smorph.validate(n)
    assert {i.invariant for i in issues} == {"arbors.rows", "arbors.profiles", "arbors.diameters"}
    assert any("ellipses" in i.message for i in issues if i.invariant == "arbors.profiles")


def test_a_failure_in_the_rows_of_the_spines_does_not_hide_the_attachment(files):
    path = _corrupt(
        files["spines"],
        lambda f: (
            _replace(f, "spines/meshes/bounds/aabb", f["spines/meshes/bounds/aabb"][:-1]),  # rows: the boxes
            f["spines/morphologies/path_distance_to_soma"].__setitem__(1, 2.0),  # attachment
        ),
    )
    assert _invariants(path) == {"spines.rows", "spines.attachment"}


def test_a_point_dataset_without_its_rows_does_not_hide_the_other_checks(files):
    path = _corrupt(
        files["spines"],
        lambda f: (
            _replace(f, "spines/morphologies/tangents", f["spines/morphologies/tangents"][:-1]),
            f["spines/attachment/afferent_surface_z"].__setitem__(1, np.nan),
        ),
    )
    assert _invariants(path) == {"spines.rows", "spines.attachment"}


def test_bad_mesh_offsets_do_not_hide_the_trees(files):
    path = _corrupt(
        files["spines"],
        lambda f: (
            f["spines/meshes/vertex_offsets"].__setitem__(1, 99),
            f["spines/meshes/structure"].__setitem__((0, 0), 1),  # a root region that does not start at 0
        ),
    )
    with smorph.load(path) as n:
        issues = smorph.validate(n)
    assert {i.invariant for i in issues} == {"spines.meshes", "spines.trees"}
    assert any("vertex_offsets" in i.message for i in issues if i.invariant == "spines.meshes")


def _to_the_axon(f: h5py.File) -> None:
    f["spines/attachment/afferent_section_id"][0] = 3  # the section 2, the axon, of 2 samples, so one segment
    f["spines/attachment/afferent_segment_id"][0] = 0


def _to_the_soma(f: h5py.File) -> None:
    f["spines/attachment/afferent_section_id"][0] = 0  # the soma, which has no segment to check


@pytest.mark.parametrize("change", [_to_the_axon, _to_the_soma], ids=["the axon", "the soma"])
def test_a_spine_may_be_on_any_section_or_on_the_soma(files, change):
    """A spine can be on the axon, and even on the soma: no issue, and no warning."""
    import warnings

    path = _corrupt(files["smorph"], change)
    with smorph.load(path) as n, warnings.catch_warnings():
        warnings.simplefilter("error")  # a warning fails the test
        assert smorph.validate(n) == []


def test_the_spines_of_a_neuron_without_arbors_are_checked_without_them(files):
    """Without the arbors, the section and the segment cannot be checked; the rest of the attachment can."""
    path = _corrupt(files["spines"], lambda f: f["spines/attachment/afferent_section_id"].__setitem__(0, 9))
    assert _invariants(path) == set()
    path = _corrupt(files["spines"], lambda f: f["spines/attachment/afferent_section_pos"].__setitem__(0, 2.0))
    assert _invariants(path) == {"spines.attachment"}


def test_an_issue_names_the_invariant(files):
    path = _corrupt(files["spines"], lambda f: f["spines/morphologies/path_distance_to_soma"].__setitem__(1, 2.0))
    with smorph.load(path) as n:
        (issue,) = smorph.validate(n)
    assert (issue.component, issue.invariant) == ("spines", "spines.attachment")
    assert str(issue).startswith("[spines.attachment] path_distance_to_soma")
    assert "path_distance_to_soma are NaN exactly for those spines" in issue.description


def test_every_invariant_that_is_checked_is_defined():
    import re
    from pathlib import Path

    from smorph._validation import INVARIANTS

    source = (Path(__file__).resolve().parents[1] / "src" / "smorph" / "_validation.py").read_text()
    used = set(re.findall(r'report\.at\("([^"]+)"\)', source))
    assert used == set(INVARIANTS), sorted(used ^ set(INVARIANTS))


def test_every_issue_carries_the_definition_of_its_invariant(files):
    path = _corrupt(files["morph"], lambda f: f["morphology/cell/arbors/structure"].__setitem__((1, 2), 2))
    with smorph.load(path) as n:
        issues = smorph.validate(n)
    assert issues and all(issue.description for issue in issues)
    assert {issue.invariant for issue in issues} == {"arbors.sections"}


@pytest.mark.parametrize(
    ("parents", "depth_first"),
    [
        ([-1], True),
        ([-1, 0, -1, 2], True),
        ([-1, 0, 0, 2, 1], False),  # the section 4 follows the subtree of the section 2, but its parent is the 1
        ([-1, -1, 0], False),  # the section 2 is a child of the root 0, after the root 1
        ([-1, 0, 1, 0, 3], True),
    ],
)
def test_depth_first(parents, depth_first):
    from smorph._validation import _is_depth_first

    assert _is_depth_first(np.array(parents)) is depth_first
