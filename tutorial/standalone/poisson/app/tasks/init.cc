#include "tasks/init.hh"

#include <cmath>

using namespace flecsi;

constexpr double PI = 3.14159;
constexpr double K = 12.0;
constexpr double L = 2.0;

void
poisson::task::eggcarton(exec::accelerator es,
  mesh::accessor m,
  mesh::field::accessor<wo, na> ua,
  mesh::field::accessor<wo, na> fa,
  mesh::field::accessor<wo, na> sa,
  mesh::field::accessor<wo, na> Aua) noexcept {
  auto u = m->mdspan<mesh::vertices>(ua);
  auto f = m->mdspan<mesh::vertices>(fa);
  auto s = m->mdspan<mesh::vertices>(sa);
  auto Au = m->mdspan<mesh::vertices>(Aua);
  const double sq_klpi = pow(PI, 2) * (pow(K, 2) + pow(L, 2));

  flog(info) << "dxdy: " << m.dxdy() << std::endl;

  es.executor().forall(j, (m->axis<mesh::y_axis>(es).layout.logical())) {
    const double y = m.value<mesh::y_axis>(j);
    for(auto i : m->axis<mesh::x_axis>().layout.logical()) {
      const double x = m.value<mesh::x_axis>(i);
      f[j][i] = sq_klpi * sin(K * PI * x) * sin(L * PI * y);
      const double solution = sin(K * PI * x) * sin(L * PI * y);
      s[j][i] = solution;
      Au[j][i] = 0.0;
      u[j][i] = 0.0;
    } // for
  }; // forall
} // eggcarton
