#ifndef POISSON_TASKS_INIT_HH
#define POISSON_TASKS_INIT_HH

#include "specialization/mesh.hh"

namespace poisson {
namespace task {

void eggcarton(flecsi::exec::accelerator,
  mesh::accessor m,
  mesh::field::accessor<flecsi::wo, flecsi::na> ua,
  mesh::field::accessor<flecsi::wo, flecsi::na> fa,
  mesh::field::accessor<flecsi::wo, flecsi::na> sa,
  mesh::field::accessor<flecsi::wo, flecsi::na> Aua) noexcept;

} // namespace task
} // namespace poisson

#endif
