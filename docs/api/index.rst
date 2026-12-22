API Reference
=============

The public API is the content of the ``smorph`` namespace (``smorph.__all__``). The pages are generated from the
docstrings of the source code.

.. currentmodule:: smorph

Opening and validating
----------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   load
   load_directory
   load_prefix
   validate
   Issue
   ValidationError
   FormatError

The neuron, its soma and its arbors
-----------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Neuron
   Soma
   Arbors
   Sections
   Section
   SectionType

Spines
------

.. autosummary::
   :toctree: generated
   :nosignatures:

   Spines
   Spine
   SpineMesh
   MeshRegion
   SpineMorphology
   ProfileSection
   SpineSkeletonReferenceFrame
   SkeletonReferenceFrameSection
   rotation_matrix

Datasets of the spines
----------------------

These classes are returned by :attr:`Spines.meshes <smorph.Spines.meshes>`,
:attr:`Spines.morphologies <smorph.Spines.morphologies>` and
:attr:`Spines.skeleton_reference_frames <smorph.Spines.skeleton_reference_frames>`. They are not exported by the
``smorph`` namespace.

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/tree.rst

   _spines.SpineMeshes
   _spines.SpineMorphologies
   _spines.SpineSkeletonReferenceFrames

Constants
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   SUPPORTED_MAJOR_VERSION
   ARBOR_TYPES
   DENDRITES
   SECTION_TYPES
   TypeArgument
   NO_PROFILE
   MEASURED
   INTERPOLATED
   ELLIPSE_COLUMNS
   SPINE_TYPES
   SPINE_TYPE_LETTERS
   INVALIDITY_NAMES
   REGION_NAMES
   UNDEFINED
   BASE
   NECK
   HEAD
