#ifndef POISSON_OPTIONS_HH
#define POISSON_OPTIONS_HH

#include <flecsi/runtime.hh>

#include <limits>
#include <stdexcept>
#include <string>

namespace poisson {

inline flecsi::program_option<flecsi::util::gid> x_extents("Mesh",
  "x-extents,x",
  "The x extents of the mesh (not with --restart).");
inline flecsi::program_option<flecsi::util::gid> y_extents("Mesh",
  "y-extents,y",
  "The y extents of the mesh (not with --restart).");
inline flecsi::program_option<std::size_t> max_iterations("max-iterations",
  "max-iterations,m",
  "The maximum number of solver iterations.",
  {{flecsi::option_default, std::numeric_limits<std::size_t>::max()}});
inline flecsi::program_option<double> error_tol("error-tolerance",
  "tolerance,t",
  "The maximum absolute residual tolerance.",
  {{flecsi::option_default, 1.0e-4}});
inline flecsi::program_option<std::string> checkpoint_path("Checkpoint",
  "checkpoint,c",
  "Write a checkpoint to this file after solving.");
inline flecsi::program_option<std::string>
  restart_path("Checkpoint", "restart,r", "Restart from this checkpoint file.");

// Check combinations of options that the parser cannot.
inline void
check_options() {
  if(restart_path.has_value()) {
    if(x_extents.has_value() || y_extents.has_value())
      throw std::invalid_argument("--x-extents and --y-extents cannot be "
                                  "used with --restart (the mesh is read "
                                  "from the checkpoint)");
  }
  else if(!x_extents.has_value() || !y_extents.has_value())
    throw std::invalid_argument("--x-extents and --y-extents are required");
}
} // namespace poisson

#endif
