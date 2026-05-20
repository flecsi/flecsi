#include "checkpoint.hh"
#include "options.hh"
#include "state.hh"

#include <flecsi/flog.hh>
#include <flecsi/io.hh>

using namespace flecsi;

namespace {
// Register the data to save or restore.  The names identify the data in the
// file, so the order of registration does not matter.
io::manifest
registry(poisson::control_policy & cp) {
  io::manifest man;
  man.add(cp.m.top, "mesh")
    .add(poisson::ud, "u")
    .add(poisson::fd, "f")
    .add(poisson::sd, "solution");
  man.add(cp.iterations, "iterations");
  return man;
}
} // namespace

void
poisson::save_checkpoint(control_policy & cp) {
  auto & s = cp.scheduler();
  flog(info) << "Writing checkpoint " << checkpoint_path.value() << " after "
             << cp.iterations << " iterations" << std::endl;
  // Write checkpoint
  auto file = io::checkpoint_file::open<true>(
    checkpoint_path.value(), s.runtime().processes());
  registry(cp).checkpoint<true>(s, file);
} // save_checkpoint

void
poisson::load_checkpoint(control_policy & cp) {
  auto & s = cp.scheduler();
  // Read checkpoint
  auto file = io::checkpoint_file::open<false>(
    restart_path.value(), s.runtime().processes());
  registry(cp).checkpoint<false>(s, file);
  flog(info) << "Restarting from " << restart_path.value() << " after "
             << cp.iterations << " iterations" << std::endl;
} // load_checkpoint
