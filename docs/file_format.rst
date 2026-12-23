File format
===========

smorph reads HDF5 files of ``smorph_version`` 1.x and never writes them. This page gives an overview of what the
reader expects: the groups, the datasets and their shapes, the frames, and the missing values. The classes that
give access to each group are in the :doc:`api/index`, and :func:`smorph.validate` checks the invariants listed
here and a few more.

Files
-----

========================== =================================================
File                       Groups
========================== =================================================
``<prefix>.morph``         ``/morphology``
``<prefix>.spines``        ``/spines``
``<prefix>.smorph``        both ``/morphology`` and ``/spines``
========================== =================================================

The groups a file has say what it holds, not its extension. A file has ``/morphology``, ``/spines`` or both, and
the files of one neuron must have the same ``smorph_version`` and the same ``neuron``.

Root attributes
~~~~~~~~~~~~~~~

``smorph_version``
   Two integers, ``[major, minor]``. The reader accepts the major version
   :data:`smorph.SUPPORTED_MAJOR_VERSION` (1) and any minor version.
``neuron``
   The name of the neuron. It names the group ``/morphology/<neuron>``: a string without ``/``, other than
   ``detail``.

Opening a file checks that the groups have their required members, and reads no data. A file that does not follow
the format raises :class:`~smorph.FormatError`.

Notation
~~~~~~~~

``N``
   rows of ``points``, the soma contour included.
``M``
   rows of ``structure``, the soma included (``M - 1`` sections).
``c``
   samples of the soma contour; ``D = N - c``.
``R``
   points of a profile ring.
``S``
   number of spines.
``P``, ``Q``
   points and sections (or regions) of the trees of all the spines together.

Lengths are in micrometers.

``/morphology``
---------------

The ``/morphology/detail`` group is required but may be empty.

.. code-block:: text

   /morphology/<neuron>/points                   float64  [N, 4]     x, y, z, effective diameter
   /morphology/<neuron>/structure                int64    [M, 3]     offset, type, parent
   /morphology/detail/soma/mesh/vertices         float32  [V, 3]
   /morphology/detail/soma/mesh/triangles        uint32   [T, 3]
   /morphology/detail/arbors/diameters           float32  [D, 3]     minimum, maximum, mean
   /morphology/detail/arbors/profiles            float32  [D, R, 3]  contour of the cross-section
   /morphology/detail/arbors/ellipses            float32  [D, 12]    see smorph.ELLIPSE_COLUMNS
   /morphology/detail/arbors/profile_status      uint8    [D]        0 none, 1 measured, 2 interpolated
   /morphology/detail/arbors/perimeter           float32  [D]
   /morphology/detail/arbors/path_distances_from_section_start  float32  [D]
   /morphology/detail/arbors/section_branch      int64    [M]

* ``/morphology/<neuron>`` has the layout of a MorphIO ``.h5`` morphology. Its ``points`` and ``structure`` are
  contiguous and uncompressed, so that MorphIO can read the group itself.
* Row 0 of ``structure`` is the soma: offset 0, type 1, parent -1. Its samples, the first rows of ``points``, are
  the soma contour: one point per root section, with diameter 0. The soma is not a section.
* The other rows are the sections. The parent of a root section is 0, and that of any other section is the row of
  an earlier section. The types are those of MorphIO: 0 undefined, 2 axon, 3 basal dendrite, 4 apical dendrite
  (:class:`~smorph.SectionType`).
* The details (``detail/arbors``) have **no row for the soma contour**: row ``j`` is the sample ``j + c`` of
  ``points``.
* ``detail/soma`` and ``detail/arbors`` are optional. ``detail/arbors`` may have a ``loops`` subgroup, which smorph
  does not read, and the attribute ``smoothing_radius``.

``/spines``
-----------

.. code-block:: text

   /spines                                 attributes: number_spines, frame, units
   /spines/properties/type                 [S]       one letter per spine: u, m, t, b, s, f, l, x
   /spines/properties/invalidity           uint8 [S] 0 for a valid spine
   /spines/attachment/afferent_section_id          int32   [S]
   /spines/attachment/afferent_section_pos         float32 [S]
   /spines/attachment/afferent_segment_id          int32   [S]
   /spines/attachment/afferent_segment_offset      float32 [S]
   /spines/attachment/afferent_center_{x,y,z}      float32 [S]
   /spines/attachment/afferent_surface_{x,y,z}     float32 [S]
   /spines/attachment/rotation_quaternion          float32 [S, 4]   x, y, z, w

   /spines/morphologies/points             float32 [P, 4]    x, y, z, effective diameter
   /spines/morphologies/structure          int32   [Q, 3]    offset, type, parent
   /spines/morphologies/regions            uint8   [P]
   /spines/morphologies/diameters          float32 [P, 3]
   /spines/morphologies/perimeters         float32 [P]
   /spines/morphologies/tangents           float32 [P, 3]
   /spines/morphologies/ellipses           float32 [P, 5]    semi_major, semi_minor, major axis x, y, z
   /spines/morphologies/profiles           float32 [P, R, 3]
   /spines/morphologies/path_distances_from_section_start   float32 [P]
   /spines/morphologies/flatnesses                 float32 [S]
   /spines/morphologies/path_distance_to_soma      float32 [S]
   /spines/morphologies/euclidean_distance_to_soma float32 [S]

   /spines/skeleton_reference_frames/points      float32 [K, 4]   x, y, z, diameter
   /spines/skeleton_reference_frames/structure   int32   [Q, 2]   offset, parent

   /spines/meshes/vertices                 float32 [V, 3]
   /spines/meshes/triangles                int32   [T, 3]    indices local to the spine
   /spines/meshes/vertex_offsets           int64   [S + 1]
   /spines/meshes/triangle_offsets         int64   [S + 1]
   /spines/meshes/structure                int32   [Q, 3]    face_offset, region_type, parent
   /spines/meshes/bounds/aabb              float32 [S, 6]    xmin, ymin, zmin, xmax, ymax, zmax
   /spines/meshes/bounds/obb/{center,extents}      float32 [S, 3]
   /spines/meshes/bounds/obb/{axes,orientations}   float32 [S, 3, 3]

* Row ``s`` of every per-spine dataset is the spine ``s``: the index of a spine is its row.
* The attributes ``type_letters`` and ``type_names`` of ``properties/type``, and ``invalidity_names`` of
  ``properties/invalidity``, name the spine types and the reasons of invalidity. Without them the reader uses
  :data:`smorph.SPINE_TYPES`, :data:`smorph.SPINE_TYPE_LETTERS` and :data:`smorph.INVALIDITY_NAMES`.
* The profile morphologies, the skeleton reference frames and the meshes of all the spines are stored together, as
  trees without offsets per spine: root section ``s`` (the ``s``-th section with parent -1) is spine ``s``.
* The meshes of the spines are concatenated, and ``vertex_offsets`` and ``triangle_offsets`` locate each one. The
  triangles are cut into anatomical regions by their order, as ``meshes/structure`` says.
* The regions are 0 undefined, 1 base, 2 neck and 3 head (:data:`smorph.REGION_NAMES`). A branched spine has
  several necks and heads.
* The ``afferent_*`` names are those of SONATA.

Frames
------

Neuron frame
   The soma, the arbors and ``/spines/attachment`` are in the frame of the neuron.
Local frame of a spine
   The profile morphology, the skeleton reference frame and the mesh of a spine are in its own frame: the origin is
   the point of the surface of the dendrite where the spine starts (``afferent_surface``), and the Y axis is along
   the spine.

A point goes from the local frame to the neuron frame with
``p_neuron = R(rotation_quaternion) · p_local + afferent_surface``, where ``rotation_quaternion`` is a unit
quaternion ``x, y, z, w`` (:meth:`smorph.Spine.to_neuron_frame`). The attribute ``frame`` of ``/spines`` states the
frames of the datasets.

Missing values
--------------

The files mark what is absent with NaN for the floating-point values, and with -1 for an index. smorph returns the
values as stored.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Where
     - Value
   * - A sample without a cross-section profile: ``profiles``, ``ellipses`` and ``perimeter`` of the arbors
       (``profile_status`` is 0)
     - NaN. The three diameters are then equal, and equal to the node diameter.
   * - Row 0 of ``structure`` (the soma): parent; ``section_branch``
     - -1
   * - A root section of a spine tree (``morphologies``, ``skeleton_reference_frames``, ``meshes``): parent
     - -1
   * - A spine that is not on the morphology: ``afferent_section_id``, ``afferent_segment_id``
     - -1 (the ids of the sections start at 1, as in SONATA: the section in smorph is ``afferent_section_id - 1``)
   * - A spine that is not on the morphology: ``afferent_section_pos``, ``afferent_segment_offset``,
       ``afferent_center_{x,y,z}``
     - NaN. ``afferent_surface_{x,y,z}`` is never NaN.
   * - A spine without a mesh (no triangle between its offsets): ``meshes/bounds``
     - NaN
   * - A spine without data in a tree (``morphologies``, ``skeleton_reference_frames``)
     - A single placeholder section of one point, NaN, with the type 0.
   * - A spine without a value: ``flatnesses``, ``path_distance_to_soma``
     - NaN
   * - ``Spines.mesh_indices``, built by smorph: a spine without a mesh
     - -1

``Spine.has_mesh``, ``Spine.has_profiles`` and ``Spine.has_skeleton_reference_frame`` say whether a spine has the
data, and ``Spine.mesh``, ``Spine.morphology`` and ``Spine.skeleton_reference_frame`` are ``None`` when it has not.
