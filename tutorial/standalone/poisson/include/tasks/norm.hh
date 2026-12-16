#ifndef POISSON_TASKS_NORM_HH
#define POISSON_TASKS_NORM_HH

#include "specialization/mesh.hh"

namespace poisson {
namespace task {

double diff(mesh::accessor m,
  mesh::field::accessor<flecsi::ro, flecsi::na> aa,
  mesh::field::accessor<flecsi::ro, flecsi::na> ba) noexcept;

double scale(mesh::accessor m, double sum) noexcept;

void discrete_operator(mesh::accessor m,
  mesh::field::accessor<flecsi::ro, flecsi::ro> ua,
  mesh::field::accessor<flecsi::wo, flecsi::na> Aua) noexcept;

} // namespace task
} // namespace poisson

#endif
