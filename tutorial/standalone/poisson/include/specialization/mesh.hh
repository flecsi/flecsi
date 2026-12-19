#ifndef POISSON_SPECIALIZATION_MESH_HH
#define POISSON_SPECIALIZATION_MESH_HH

#include <flecsi/data.hh>
#include <flecsi/execution.hh>
#include <flecsi/flog.hh>

#include <tuple>

namespace poisson {
namespace detail {

struct mesh_topology
  : flecsi::topo::specialization<flecsi::topo::narray, mesh_topology> {

  enum index_space { vertices };
  enum axis { x_axis, y_axis };

  using index_spaces = has<vertices>;
  using axes = has<x_axis, y_axis>;

  static coloring color(flecsi::Color num_colors, base::gcoord axis_extents) {
    base::index_definition idef;
    idef.axes = base::make_axes(num_colors, axis_extents);
    for(auto & a : idef.axes) {
      a.hdepth = 1;
    }

    return {{idef}};
  } // color

  /*--------------------------------------------------------------------------*
    Policy Information.
   *--------------------------------------------------------------------------*/

  // Required by narray; geometry is passed separately in mesh::accessor.
  struct meta_data {};

  template<auto>
  static constexpr flecsi::PrivilegeCount privilege_count = 2;

  /*--------------------------------------------------------------------------*
    Interface.
   *--------------------------------------------------------------------------*/

  template<class B>
  struct interface : B {
    template<mesh_topology::axis A>
    KOKKOS_INLINE_FUNCTION base::axis_info axis() const {
      return B::template axis<mesh_topology::vertices, A>();
    }
    template<mesh_topology::axis A>
    base::axis_info axis(auto s) const {
      return B::template axis<mesh_topology::vertices, A>(s);
    }

    template<mesh_topology::axis A>
    KOKKOS_INLINE_FUNCTION auto vertices() const {
      return vertices(axis<A>());
    }
    template<mesh_topology::axis A>
    auto vertices(auto s) const {
      return vertices(axis<A>(s));
    }

    template<mesh_topology::axis A>
    KOKKOS_INLINE_FUNCTION auto red(flecsi::util::id row) const {
      // The checkerboard extends across colors.  The (boundary) point with
      // global ID (0,0) is red; row is local, and 0 in the space of the
      // stride_view is the first interior vertex.
      return flecsi::util::stride_view(vertices<A>(),
        2,
        (axis<(A == x_axis ? y_axis : x_axis)>().global_id(row) +
          axis<A>().global_id(1)) %
          2);
    }

    template<mesh_topology::axis A>
    KOKKOS_INLINE_FUNCTION auto black(flecsi::util::id row) const {
      return red<A>(row + 1);
    }

  private:
    KOKKOS_INLINE_FUNCTION static auto vertices(const base::axis_info & a) {
      // The outermost layer is either ghosts or fixed boundaries:
      return flecsi::topo::make_ids<mesh_topology::vertices>(
        flecsi::util::iota_view<flecsi::util::id>(1, a.layout.extent() - 1));
    }
  }; // struct interface

}; // struct mesh_topology

} // namespace detail

struct mesh : flecsi::data::arg_tag {
  using topology = detail::mesh_topology;
  using ptr = topology::ptr;
  using gcoord = topology::base::gcoord;
  using index_space = topology::index_space;
  using axis = topology::axis;
  using enum topology::index_space;
  using enum topology::axis;

  // The task receives spacing and a bound read-only topology accessor.
  struct accessor : flecsi::data::params_tag {
    using base_type = topology::accessor<flecsi::ro>;

    accessor(base_type top, double x, double y) : acc(top), x(x), y(y) {}

    auto flecsi_params() {
      return std::tie(acc, x, y);
    }

    KOKKOS_INLINE_FUNCTION auto * operator->() const {
      return &acc;
    }

    KOKKOS_INLINE_FUNCTION double xdelta() const {
      return x;
    }

    KOKKOS_INLINE_FUNCTION double ydelta() const {
      return y;
    }

    KOKKOS_INLINE_FUNCTION double dxdy() const {
      return xdelta() * ydelta();
    }

    template<topology::axis A>
    KOKKOS_INLINE_FUNCTION double value(flecsi::util::id i) const {
      return (A == topology::x_axis ? xdelta() : ydelta()) *
             acc.axis<A>().global_id(i);
    }

  private:
    base_type acc;
    double x, y;
  }; // struct accessor

  using field = flecsi::field<double>;

  ptr top;
  double xdelta{}, ydelta{};

  topology::topology & operator*() const {
    return *top;
  }

  auto flecsi_arg() const {
    return std::tie(*top, xdelta, ydelta);
  }
};

} // namespace poisson

#endif
