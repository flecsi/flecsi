#include "solve.hh"
#include "checkpoint.hh"
#include "options.hh"
#include "poisson.hh"
#include "state.hh"
#include "tasks/norm.hh"
#include "tasks/smooth.hh"

#include <flecsi/execution.hh>
#include <flecsi/flog.hh>
#include <flecsi/utilities.hh>

using namespace flecsi;

void
poisson::action::solve(control_policy & cp) {
  util::annotation::rguard<solve_region> guard;
  auto & s = cp.scheduler();
  double err{std::numeric_limits<double>::max()};

  const unsigned short sub = 100;

  // The tracing utility traces and optimizes loops during a Legion run. In this
  // case a do-while loop will be analysed at every calls to the solve action.
  // The trace is created before the loop; note that the object is static so the
  // identifier of the trace remains the same across the calls to the solver
  // action. The following call to the skip method ensure that the first loop of
  // the do-while loop will not be traced which is required for specific Legion
  // implementation. Inside the loop a guard is created. This creation starts
  // the tracing and its destruction at the end of the do-while loop stops the
  // trace.
  static exec::trace t;
  t.skip();
  do {
    auto g = t.make_guard();
    // Annotation to time each cycle of the poisson solve
    util::annotation::guard<util::annotation::execution,
      util::annotation::detail::low>
      aguard("poisson-cycle");
    for(auto i = sub; i--;) {
      s.execute<task::red>(exec::on, cp.m, ud(*cp.m), fd(*cp.m));
      s.execute<task::black>(exec::on, cp.m, ud(*cp.m), fd(*cp.m));
    } // for
    cp.iterations += sub;

    s.execute<task::discrete_operator>(cp.m, ud(*cp.m), Aud(*cp.m));
    auto residual =
      s.reduce<task::diff, exec::fold::sum>(cp.m, fd(*cp.m), Aud(*cp.m));
    err = std::sqrt(residual.get());
    flog(info) << "residual: " << err << " (" << cp.iterations << " iterations)"
               << std::endl;
    flog::flush();
  } while(err > error_tol.value() && cp.iterations < max_iterations.value());

  if(checkpoint_path.has_value())
    save_checkpoint(cp);
} // solve
