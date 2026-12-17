Poisson
*******

This example is designed to be used as a template for creating
FleCSI-based application codes and is intended as the last example in
the tutorial. As such, this example provides the following components:

* a basic CMake build system

* a simple control policy

* a standard FleCSI-based *main* function

We discuss each of these individually. However, in general, to use this
example as a template for a real application, you should just change all
occurrences of ``poisson`` to whatever namespace name you would like to
use for your project.

Build system
++++++++++++

The build system uses standard CMake and is entirely defined in
CMakeLists.txt:

.. literalinclude:: ../../../tutorial/standalone/poisson/CMakeLists.txt
   :language: cmake

To prepare this file for your project, you should do the following:

* Change ``poisson`` to the name of your project wherever it occurs.

* Update and add source files to the project.

* Add any dependencies.

For the most part, if you wish to extend this tutorial in any way, you
will need a working knowledge of CMake. Documentation for CMake is
`here`__.

__ https://cmake.org/documentation

Control policy
++++++++++++++

The control policy for this example is located in
*specialization/control.hh*. This implementation is consistent with the
examples in :doc:`control` Tutorial.

.. figure:: images/poisson.svg
   :align: center

   Control Policy for the Poisson Stand-Alone Application.

Main function
+++++++++++++

The *main* function for this example is located in ``poisson.cc``.
Unless you need to initialize additional runtimes that are not handled
internally by FleCSI, you can likely use this file as is (with a different namespace name).

.. literalinclude:: ../../../tutorial/standalone/poisson/app/poisson.cc
   :language: cpp

Checkpoint and restart
++++++++++++++++++++++

FleCSI can save the state of a simulation to disk and restart from it
later (in a separate job submission, say, or after a failure).
The ``io::manifest`` class is a registry of what to save.
It writes to and reads from ``io::checkpoint_file`` objects, which hold
parallel HDF5 files.

The Poisson example has two options to control this.
On restart, the mesh is read from the checkpoint, so the mesh extents
must not be given; otherwise, they are required.

The data to checkpoint are registered in ``checkpoint.cc``.
Registering a topology with ``add`` returns an object to which its
fields can be added.
Besides topologies and fields, any serializable value (see
``util::serial``) can be registered: here, the number of completed
solver iterations, which is stored in the control policy.
Each ``add`` takes an optional name under which the data is stored in
the file.
Field definitions declared statically may be added under their variable names.
Without one, topologies and other data are numbered in the order of
registration (and fields by their field ID), so saving and restoring
would have to register them in the same order.
With names, as here, the order does not matter.
Saving and restoring must still register the same data, so both use the
same function:

.. literalinclude:: ../../../tutorial/standalone/poisson/app/checkpoint.cc
  :language: cpp
  :start-after: namespace {
  :end-before: } // namespace

After the solver loop finishes (either by converging or by reaching the
iteration limit given with ``-m``), the ``solve`` action writes a
checkpoint if ``--checkpoint`` was given:

.. literalinclude:: ../../../tutorial/standalone/poisson/app/checkpoint.cc
  :language: cpp
  :start-after: // Write checkpoint
  :end-before: } // save_checkpoint

The second argument to ``checkpoint_file::open`` is the number of
processes that share each file.
Using all processes produces one file; with a smaller number, each
group of processes writes its own file and the group number is inserted
before the file extension.
Restoring must use the same value:

.. literalinclude:: ../../../tutorial/standalone/poisson/app/checkpoint.cc
  :language: cpp
  :start-after: // Read checkpoint
  :end-before: flog(info)

On restart, ``load`` creates the mesh from the saved coloring, restores
its specialization-specific metadata (here the mesh spacing), and
restores the field values and the iteration count.
The ``init_mesh`` action therefore loads the checkpoint instead of
allocating the mesh:

.. literalinclude:: ../../../tutorial/standalone/poisson/app/initialize.cc
  :language: cpp
  :start-at: if(restart_path.has_value())
  :end-before: flog(info)

The ``problem`` action is skipped on restart, because its fields have
been restored.
For example, the solver can be stopped after 500 iterations and then
continued until it converges:

.. code-block:: console

  $ ./app/poisson -x 64 -y 64 -m 500 --checkpoint poisson.h5
  $ ./app/poisson --restart poisson.h5

Building the Poisson application
++++++++++++++++++++++++++++++++

:doc:`../build` FleCSI somewhere on your system and make sure
that the location is set in your ``CMAKE_PREFIX_PATH`` environment
variable. Then, you can build this example like:

.. code-block:: console

  $ mkdir build
  $ cd build
  $ cmake ..
  $ make

.. vim: set tabstop=2 shiftwidth=2 expandtab fo=cqt tw=72 :
