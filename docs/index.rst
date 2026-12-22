smorph
======

.. image:: _static/smorph-banner.svg
   :alt: SMorph: a library for reading skeletonized neuron morphologies with segmented spines
   :width: 100%
   :class: dark-light

**smorph** is a small Python library that reads skeletonized neuron morphologies with dendritic spines, from the
HDF5 files ``<prefix>.morph`` (the soma and the arbors), ``<prefix>.spines`` (the spines) and ``<prefix>.smorph``
(both in one file). It reads ``smorph_version`` 1.x of the format.

It reads the files and nothing else: it gives access to what they store, as they store it, with NumPy and h5py.
MorphIO is optional (``pip install "smorph[morphio]"``): it builds the neuron as a MorphIO morphology.

.. code-block:: python

   import smorph

   with smorph.load("neuron.smorph") as neuron:
       neuron.soma.points, neuron.soma.vertices, neuron.soma.triangles
       section = neuron.arbors.sections[0]
       section.type_name, section.children, section.diameters
       spine = neuron.spines[12]
       spine.type, spine.valid, spine.length
       spine.mesh.regions_of("head")
       neuron.spines.filter(type="mushroom", valid=True)
       smorph.validate(neuron)          # [] when every invariant holds

The data are read lazily; ``neuron.load_all()`` reads everything and closes the files. To extend the readers,
subclass them and set the class attributes through which smorph builds the components (see :class:`~smorph.Neuron`).

smorph is developed by the `Open Brain Institute <https://www.openbraininstitute.org/>`_ and released under the
Apache-2.0 license. The source code is at https://github.com/openbraininstitute/smorph.

.. toctree::
   :maxdepth: 2
   :hidden:

   file_format
   api/index
