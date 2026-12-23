"""The soma: ``/morphology/<neuron>/soma`` (its points) and ``/morphology/detail/soma`` (its mesh).
The points are what MorphIO takes as the soma (:meth:`smorph.Neuron.to_morphio`): one point, or a contour of three or
more points around the soma. The mesh is its surface. Its topology and its measurements (area, volume, bounding boxes,
fitted shapes) are not read: they are computed from the mesh.
"""

from __future__ import annotations

import numpy as np

from ._group import Group
from ._io import FormatError


class Soma:
    """The soma: its points and its surface mesh, in the neuron frame, in micrometers."""

    def __init__(self, group: Group, mesh: Group | None = None):
        self._group = group
        self._mesh = mesh

    def __repr__(self) -> str:
        # The sizes of the datasets: the repr reads no data.
        mesh = (
            ""
            if self._mesh is None
            else (
                f", vertices={self._mesh.shape('mesh/vertices')[0]}, triangles={self._mesh.shape('mesh/triangles')[0]}"
            )
        )
        return f"Soma(points={self.number_points}{mesh})"

    def preload(self) -> None:
        """Reads every dataset of the soma, so that the files can be closed."""
        self._group.preload()
        if self._mesh is not None:
            self._mesh.preload()

    @property
    def points(self) -> np.ndarray:
        """float32 ``[k, 4]``: x, y, z, diameter. One point (the center of the soma and its diameter), or a contour of
        three or more points around it, in order; the diameter of a contour point is ignored."""
        return self._group.read("points")

    @property
    def number_points(self) -> int:
        """``k``, the points of the soma."""
        return int(self._group.shape("points")[0])

    @property
    def has_mesh(self) -> bool:
        """Whether the files have the surface mesh of the soma (``/morphology/detail/soma``)."""
        return self._mesh is not None

    def _mesh_group(self) -> Group:
        if self._mesh is None:
            raise FormatError("The files have no soma mesh ([ /morphology/detail/soma ]).")
        return self._mesh

    @property
    def vertices(self) -> np.ndarray:
        """float32 ``[V, 3]``: the vertices of the surface mesh.
        Raises:
            FormatError: The files have no soma mesh (:attr:`has_mesh`).
        """
        return self._mesh_group().read("mesh/vertices")

    @property
    def triangles(self) -> np.ndarray:
        """uint32 ``[T, 3]``: vertex indices of every triangle of the surface mesh.
        Raises:
            FormatError: The files have no soma mesh (:attr:`has_mesh`).
        """
        return self._mesh_group().read("mesh/triangles")
