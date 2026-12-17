#------------------------------------------------------------------------------#
# Add application headers.
#------------------------------------------------------------------------------#

include_directories(${PROJECT_SOURCE_DIR}/include)

#------------------------------------------------------------------------------#
# Add an executable.
#------------------------------------------------------------------------------#

add_executable(poisson
  poisson.cc
  analyze.cc
  checkpoint.cc
  finalize.cc
  initialize.cc
  problem.cc
  solve.cc
  tasks/init.cc
  tasks/io.cc
  tasks/norm.cc
  tasks/smooth.cc
)

#------------------------------------------------------------------------------#
# Add the FleCSI libraries and dependencies.
#------------------------------------------------------------------------------#

target_link_libraries(poisson FleCSI::FleCSI)

#------------------------------------------------------------------------------#
# Add unit test
#------------------------------------------------------------------------------#

add_unit(poisson ARGUMENTS -x 64 -y 64)

# Stop early and write a checkpoint, then restart from it and converge.
add_unit(poisson-checkpoint TARGET poisson
  ARGUMENTS -x 64 -y 64 -m 500 --checkpoint poisson.h5)
add_unit(poisson-restart TARGET poisson
  ARGUMENTS --restart poisson.h5)
if(ENABLE_UNIT_TESTS)
  set_tests_properties(poisson-restart PROPERTIES DEPENDS poisson-checkpoint)
endif()
