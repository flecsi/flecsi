#ifndef POISSON_CHECKPOINT_HH
#define POISSON_CHECKPOINT_HH

#include "specialization/control.hh"

namespace poisson {

void save_checkpoint(control_policy &);
void load_checkpoint(control_policy &);

} // namespace poisson

#endif
