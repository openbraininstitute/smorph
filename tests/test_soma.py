from __future__ import annotations

import numpy as np

import smorph
from _writer import SOMA


def test_points(neuron):
    soma = neuron.soma
    assert soma.points.shape == (4, 4) and soma.points.dtype == np.float32 and soma.number_points == 4
    np.testing.assert_array_equal(soma.points, SOMA)
    assert not soma.points.flags.writeable


def test_mesh(neuron):
    soma = neuron.soma
    assert soma.has_mesh
    assert len(soma.vertices) == 4 and len(soma.triangles) == 4
    assert soma.vertices.shape == (4, 3) and soma.vertices.dtype == np.float32
    assert soma.triangles.dtype == np.uint32
    assert repr(soma) == "Soma(points=4, vertices=4, triangles=4)"


def test_the_soma_is_its_points_and_its_mesh_only():
    """The topology and the measurements of the soma are computed from the mesh, not read."""
    public = {name for name in vars(smorph.Soma) if not name.startswith("_")}
    assert public == {"points", "number_points", "has_mesh", "vertices", "triangles", "preload"}
    assert not hasattr(smorph, "MeshQuality") and not hasattr(smorph, "SomaMeasurements")
