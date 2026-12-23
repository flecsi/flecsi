flecsi_headers(
  hdf5.hh
)

set(unstructured_INPUTS
  ${CMAKE_SOURCE_DIR}/flecsi/topo/unstructured/test/simple-4x4.fixed.0
  ${CMAKE_SOURCE_DIR}/flecsi/topo/unstructured/test/simple-4x4.fixed.1
  ${CMAKE_SOURCE_DIR}/flecsi/topo/unstructured/test/simple-4x4.fixed.2
  ${CMAKE_SOURCE_DIR}/flecsi/topo/unstructured/test/simple-4x4.fixed.3
)

flecsi_add_test(hdf5_checkpoint
  SOURCES
    test/hdf5_restart.cc
  INPUTS
    "${unstructured_INPUTS}"
  PROCS 4
)

# Add a second test that runs the same binary with --restart flag
flecsi_add_target_test(hdf5_restart
  TARGET hdf5_checkpoint
  PROCS 4
  ARGUMENTS --restart
)

if(ENABLE_UNIT_TESTS)
  set_tests_properties(hdf5_restart PROPERTIES DEPENDS "hdf5_checkpoint")
endif()

if(FLECSI_BACKEND STREQUAL "legion")
  # HDF5 checkpoint/restart tests with varying colors per rank
  # These tests use 4 colors (from simple-4x4.fixed) with varying rank counts

  # Test 1: 4 colors, 4 ranks (1 color per rank)
  flecsi_add_target_test(hdf5_checkpoint_4c_4r
    TARGET hdf5_checkpoint
    PROCS 4
    ARGUMENTS --test-name 4c_4r
    INPUTS
      "${unstructured_INPUTS}"
  )

  flecsi_add_target_test(hdf5_restart_4c_4r
    TARGET hdf5_checkpoint
    PROCS 4
    ARGUMENTS --restart --test-name 4c_4r
  )

  # Test 2: 4 colors, 2 ranks (2 colors per rank)
  flecsi_add_target_test(hdf5_checkpoint_4c_2r
    TARGET hdf5_checkpoint
    PROCS 2
    ARGUMENTS --test-name 4c_2r
    INPUTS
      "${unstructured_INPUTS}"
  )

  flecsi_add_target_test(hdf5_restart_4c_2r
    TARGET hdf5_checkpoint
    PROCS 2
    ARGUMENTS --restart --test-name 4c_2r
  )

  # Test 3: 4 colors, 1 rank (4 colors per rank)
  flecsi_add_target_test(hdf5_checkpoint_4c_1r
    TARGET hdf5_checkpoint
    PROCS 1
    ARGUMENTS --test-name 4c_1r
    INPUTS
      "${unstructured_INPUTS}"
  )

  flecsi_add_target_test(hdf5_restart_4c_1r
    TARGET hdf5_checkpoint
    PROCS 1
    ARGUMENTS --restart --test-name 4c_1r
  )

  if(ENABLE_UNIT_TESTS)
    set_tests_properties(hdf5_restart_4c_4r PROPERTIES DEPENDS "hdf5_checkpoint_4c_4r")
    set_tests_properties(hdf5_restart_4c_2r PROPERTIES DEPENDS "hdf5_checkpoint_4c_2r")
    set_tests_properties(hdf5_restart_4c_1r PROPERTIES DEPENDS "hdf5_checkpoint_4c_1r")
  endif()
endif()
