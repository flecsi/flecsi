#include "poisson.hh"
#include "analyze.hh"
#include "finalize.hh"
#include "initialize.hh"
#include "options.hh"
#include "problem.hh"
#include "solve.hh"
#include "specialization/control.hh"
#include "state.hh"

#include <flecsi/config.hh>
#include <flecsi/execution.hh>
#include <flecsi/flog.hh>

#include <iostream>
#include <stdexcept>

int
main(int argc, char ** argv) {
  flecsi::getopt g;
  try {
    g(argc, argv);
    poisson::check_options();
  }
  catch(std::logic_error const & e) {
    std::cerr << e.what() << '\n' << g.usage(argc ? argv[0] : "");
    return 1;
  }
  flecsi::util::annotation::rguard<main_region> main_guard;
  const flecsi::run::dependencies_guard dg;
  flecsi::run::config cfg;
#if FLECSI_BACKEND == FLECSI_BACKEND_legion
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
  cfg.legion = {"", "-ll:gpu", "1"};
#elif defined(KOKKOS_ENABLE_OPENMP)
  cfg.legion = {"", "-ll:ocpu", "1", "-ll:onuma", "0"};
#endif
#endif
  flecsi::runtime run(cfg);
  flecsi::flog::add_output_stream(std::clog, true);
  return run.control<poisson::control>();
} // main
