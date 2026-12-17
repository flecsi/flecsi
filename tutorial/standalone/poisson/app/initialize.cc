#include "initialize.hh"
#include "checkpoint.hh"
#include "options.hh"
#include "specialization/control.hh"
#include "state.hh"

#include <flecsi/flog.hh>

using namespace flecsi;

void
poisson::action::init_mesh(control_policy & cp) {
  auto & s = cp.scheduler();

  if(restart_path.has_value()) {
    // The checkpoint reallocates the mesh and restores its geometry.
    load_checkpoint(cp);
    return;
  }

  flog(info) << "Initializing " << x_extents.value() << "x" << y_extents.value()
             << " mesh" << std::endl;
  flecsi::flog::flush();

  mesh::gcoord axis_extents{x_extents.value(), y_extents.value()};

  // The physical domain is the unit square.
  cp.m.xdelta = 1.0 / (axis_extents[0] - 1);
  cp.m.ydelta = 1.0 / (axis_extents[1] - 1);

  s.allocate(
    cp.m.top, mesh::topology::color(s.runtime().processes(), axis_extents));
} // init_mesh
