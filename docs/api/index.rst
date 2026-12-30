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

The groups of ``/spines`` that :class:`~smorph.Spines` returns, as :attr:`~smorph.Spines.meshes`,
:attr:`~smorph.Spines.morphologies` and :attr:`~smorph.Spines.skeleton_reference_frames`:

.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: autosummary/tree.rst

   SpineMeshes
   SpineMorphologies
   SpineSkeletonReferenceFrames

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
   ProfileStatus
   NO_PROFILE
   MEASURED
   INTERPOLATED
   ELLIPSE_COLUMNS
   SPINE_TYPES
   SPINE_TYPE_LETTERS
   INVALIDITY_NAMES
   Region
   REGION_NAMES
   UNDEFINED
   BASE
   NECK
   HEAD
