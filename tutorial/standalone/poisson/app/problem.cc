#include "problem.hh"
#include "options.hh"
#include "poisson.hh"
#include "state.hh"
#include "tasks/init.hh"
#include "tasks/io.hh"

#include <flecsi/execution.hh>

using namespace flecsi;

void
poisson::action::problem(control_policy & cp) {
  if(restart_path.has_value())
    return; // the fields were restored from the checkpoint
  util::annotation::rguard<problem_region> guard;
  auto & s = cp.scheduler();
  s.execute<task::eggcarton>(
    exec::on, cp.m, ud(*cp.m), fd(*cp.m), sd(*cp.m), Aud(*cp.m));
  s.execute<task::io>(exec::on, cp.m, ud(*cp.m), "init");
  s.execute<task::io>(exec::on, cp.m, sd(*cp.m), "actual");

  flog::flush();
} // problem
