// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_TOPO_UNSTRUCTURED_TYPES_HH
#define FLECSI_TOPO_UNSTRUCTURED_TYPES_HH

#include "flecsi/data/copy_plan.hh"
#include "flecsi/data/field_info.hh"
#include "flecsi/data/topology.hh"
#include "flecsi/data/topology_accessor.hh"
#include "flecsi/topo/index.hh"
#include "flecsi/topo/types.hh"
#include "flecsi/util/common.hh"
#include "flecsi/util/crs.hh"
#include "flecsi/util/geometry/kdtree.hh"

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <span>
#include <tuple>
#include <vector>

namespace flecsi {
namespace topo {

namespace unstructured_impl {
/// \addtogroup unstructured
/// \{

/*!
  Initialize a connectivity using its transpose connectivity, e.g.,
  initializing vertex-to-cell connectivity using cell-to-vertex.

  @tparam NI Number of privileges for input connectivity.
  @tparam NO Number of privileges for output connectivity.
  @param input Conectivity used to compute the tranpose.
  @param output Connectivity to initialize from transposition.
  */
template<PrivilegeCount NI, PrivilegeCount NO>
void
transpose(
  field<util::id, data::ragged>::accessor1<privilege_repeat<ro, NI>> input,
  field<util::id, data::ragged>::mutator1<privilege_repeat<wo, NO>>
    output) noexcept {
  util::id e = 0;
  for(auto && i : input) {
    for(auto v : i)
      output[v].push_back(e);
    ++e;
  }
}

/// Communication pattern for a single pair of colors.
struct peer_entities {
  /// Local entities sent to the peer.
  std::set<util::id> shared;
  /// Local ID for (the remote ID) each entity received from the peer.
  std::map<util::id, util::id> ghost;
};

/// Information specific to a single index space and color.
/// \ingroup unstructured
struct index_color {
  /// Total number of entities stored by this color, including ghosts.
  util::id entities{}; // actually unused

  /// Entities sent to and received from other colors.
  std::map<Color, peer_entities> peers;

  /// The local allocation size for each connectivity. The vector is over
  /// all connectivities in the order given in the specialization policy.
  std::vector<std::size_t> cnx_allocs;

  /// \cond core

  /// Entities received from other colors
  auto ghosts() const {
    std::set<util::id> ghst;
    for(auto & p : peers) {
      for(auto [rid, lid] : p.second.ghost)
        ghst.insert(lid);
    }
    return ghst;
  }

  auto ghost_intervals() const {
    return rle(ghosts());
  }

  /// \endcond
}; // struct index_color

/// \}
} // namespace unstructured_impl

/// Specialization-independent definitions.
/// Name as \c base in an \c unstructured specialization.
/// \ingroup unstructured
struct unstructured_base : base {
  /// The type for specifying an index space for a single color.
  using index_color = unstructured_impl::index_color;
  /// The type for specifying communication between two colors.
  using peer_entities = unstructured_impl::peer_entities;

  using source_pointers = std::vector</* over local colors */
    std::map</* over global source colors */
      Color,
      std::vector</* over color source pointers */
        std::pair<util::id /* local offset */, util::id /* remote offset */>>>>;

  using destination_intervals = std::vector</* over local colors */
    std::vector</* over contiguous intervals */
      data::subrow>>;

  /// Information for constructing an unstructured mesh.
  struct coloring {
    /// Coloring information for a single index space.
    struct index_space {
      index_space(std::vector<std::vector<Color>> peers = {},
        std::vector<std::size_t> partitions = {})
        : peers(std::move(peers)), partitions(std::move(partitions)) {}
      struct value {};
      struct braces {
        braces(util::gid g) : g(g) {}
        util::gid g;
      };
      template<class T,
        class = std::enable_if_t<std::is_convertible_v<T &&, util::gid>>>
      [[deprecated("omit entities")]] index_space(
        std::vector<std::vector<Color>> peers,
        std::vector<std::size_t> partitions,
        T && entities,
        std::vector<index_color> colors = {},
        std::vector<std::size_t> num_intervals = {})
        : peers(std::move(peers)), partitions(std::move(partitions)),
          entities(std::forward<T>(entities)), colors(std::move(colors)),
          num_intervals(std::move(num_intervals)) {}
      [[deprecated("omit entities")]] index_space(
        std::vector<std::vector<Color>> peers,
        std::vector<std::size_t> partitions,
        value,
        std::vector<index_color> colors,
        std::vector<std::size_t> num_intervals)
        : peers(std::move(peers)), partitions(std::move(partitions)),
          colors(std::move(colors)), num_intervals(std::move(num_intervals)) {}
      [[deprecated("omit entities")]] index_space(
        std::vector<std::vector<Color>> peers,
        std::vector<std::size_t> partitions,
        braces entities,
        std::vector<index_color> colors = {},
        std::vector<std::size_t> num_intervals = {})
        : peers(std::move(peers)), partitions(std::move(partitions)),
          entities(entities.g), colors(std::move(colors)),
          num_intervals(std::move(num_intervals)) {}
      // {...,...,{},{}} now selects this constructor.
      index_space(std::vector<std::vector<Color>> peers,
        std::vector<std::size_t> partitions,
        std::vector<index_color> colors,
        std::vector<std::size_t> num_intervals = {})
        : peers(std::move(peers)), partitions(std::move(partitions)),
          colors(std::move(colors)), num_intervals(std::move(num_intervals)) {}

      /// The communication peers over all colors, i.e.,
      /// for each color, the colors for which it holds shared entities.
      std::vector<std::vector<Color>> peers;

      /// The number of entities (including ghosts) for every color.
      std::vector<std::size_t> partitions;

      /// Unused.
      /// \deprecated Omit from list-initialization.
      util::gid entities = 0;

      /// Information specific to local colors.
      /// Colors must be distributed over processes as evenly as possible,
      /// with one additional color on low-ranked processes as needed.
      std::vector<index_color> colors;

      /// Number of ghost intervals over all colors.
      std::vector<std::size_t> num_intervals;
    };

    /// The global number of colors: the number of partitions used to describe
    /// the input mesh.
    Color colors;

    /// Index-space-specific information, in the order of \c index_spaces.
    std::vector<index_space> idx_spaces;

    /// The maximum communication degree for each (global) color.
    /// This is the largest of the numbers of sending or receiving
    /// peers over all index spaces.
    std::vector<std::size_t> color_peers;

  }; // struct coloring

  template<class A>
  using borrow_array = typename A::template map_type<borrow_base::wrap>;

  static void get_part_size(std::vector<std::size_t> * vs,
    data::multi<topo::resize::Field::accessor<ro>> aa,
    exec::group::match) noexcept {
    for(auto [c, sz] : aa.components()) {
      (*vs)[c] = sz->get();
    }
  }

  /*
    Using the Mesh Index Space (MIS) ordering, compute intervals,
    and the number of intervals for each color. Also compute the
    point offsets. The references num_intervals, intervals,
    and pointers, respectively, are filled with this information.
   */
  static void idx_itvls(exec::cpu cpu,
    const std::vector<index_color> & vic,
    destination_intervals * intervals,
    source_pointers * pointers,
    field<util::id, data::ragged>::mutator<wo> ci,
    field<util::id, data::ragged>::mutator<wo> si,
    exec::group::match,
    exec::mapping::point us) noexcept {
    const auto i = us.local().index;
    auto & ic = vic[i];
    (*intervals)[i] = ic.ghost_intervals();
    auto & pts = (*pointers)[i];

    {
      std::vector<util::id> cd, sd;
      cd.reserve(ic.peers.size());
      sd.reserve(ic.peers.size());
      for(util::id co = 0, so = 0; auto const & [_, pe] : ic.peers) {
        cd.push_back(std::exchange(co, co + pe.ghost.size()));
        sd.push_back(std::exchange(so, so + pe.shared.size()));
      }
      // These are of course synchronous:
      ci.reserve(cpu.executor(), cd);
      si.reserve(cpu.executor(), sd);
    }

    auto ci1 = ci.begin(), si1 = si.begin();
    for(auto const & [global, pe] : ic.peers) {
      auto c = *ci1++, s = *si1++;
      auto & p = pts[global];
      p.reserve(pe.ghost.size());
      for(auto [rid, lid] : pe.ghost) {
        p.emplace_back(lid, rid);
        c.push_back(lid);
      }
      s.assign(pe.shared.begin(), pe.shared.end());
    } // for
  } // idx_itvls

  static void reconstruct_colors(
    topo::unstructured_base::coloring::index_space * is,
    data::multi<field<util::id, data::ragged>::accessor<ro>> cgraph,
    data::multi<field<util::id, data::ragged>::accessor<ro>> cgraph_shared,
    source_pointers * pointers,
    destination_intervals * intervals,
    exec::group::match) noexcept {

    const auto ca = cgraph.accessors(), sa = cgraph_shared.accessors();
    auto si = sa.begin();
    std::size_t p = 0;
    is->colors.resize(ca.size());

    decltype(is->peers) local_peers;

    for(auto & ic : is->colors) {
      auto & pts = (*pointers)[p];
      auto & itvls = (*intervals)[p];
      auto si1 = (*si++).begin();
      auto & peers = local_peers.emplace_back();

      for(auto & [global, g] : pts) {
        auto valid_ghost = [&](auto lid) {
          for(auto & [start, stop] : itvls) {
            if(lid >= start && lid < stop)
              return true;
          }
          return false;
        };

        // look for at least one valid ghost range
        bool valid = false;
        for(auto [lid, rid] : g) {
          if(valid_ghost(lid)) {
            valid = true;
            break;
          }
        }

        if(!valid)
          continue;

        auto & pe = ic.peers[global];
        auto s = *si1++;

        for(auto [lid, rid] : g) {
          if(valid_ghost(lid)) {
            pe.ghost[rid] = lid;
          }
        }

        for(auto es : s) {
          pe.shared.insert(es);
        }
      }

      for(auto & [k, v] : ic.peers) {
        peers.push_back(k);
      }

      p++;

      is->num_intervals.push_back(ic.ghost_intervals().size());
    } // for
    auto global_peers = util::mpi::all_gatherv(local_peers);

    for(auto & rank_peers : global_peers) {
      for(auto & local : rank_peers) {
        is->peers.push_back(local);
      }
    }

    util::mpi::all_reduce(std::span(is->partitions), MPI_SUM);

    is->num_intervals =
      util::mpi::concatv(is->num_intervals, {}, MPI_COMM_WORLD);
  }

  static void set_dests(exec::cpu s,
    field<data::intervals::Value>::accessor<wo> a,
    const destination_intervals * intervals,
    exec::group::match,
    exec::mapping::point us) noexcept {
    auto & iv = (*intervals)[us.local().index];
    flog_assert(a.span().size() == iv.size(),
      "interval size mismatch a.span (" << a.span().size() << ") != intervals ("
                                        << iv.size() << ")");
    util::id i = 0;
    for(auto & it : iv) {
      a[i++] = data::intervals::make(it, s.launch().index);
    } // for
  }

  static void get_dests(
    data::multi<field<data::intervals::Value>::accessor<ro>> aa,
    std::vector<std::vector<data::subrow>> * intervals,
    exec::group::match) noexcept {
    for(auto [c, a] : aa.components()) {
      auto & iv = intervals->emplace_back();
      for(auto & it : a.span()) {
        iv.push_back(data::intervals::unmake(it));
      }
    } // for
  }

  template<PrivilegeCount N>
  static void set_ptrs(
    field<data::copy_engine::Point>::accessor1<privilege_repeat<wo, N>> a,
    const source_pointers * points,
    exec::group::match,
    exec::mapping::point us) noexcept {
    for(auto const & [owner, ghosts] : (*points)[us.local().index]) {
      for(auto const & [local_offset, remote_offset] : ghosts) {
        a[local_offset] = data::copy_engine::point({owner, remote_offset});
      } // for
    } // for
  }

  template<PrivilegeCount N>
  static void get_ptrs(
    data::multi<
      field<data::copy_engine::Point>::accessor1<privilege_repeat<ro, N>>> aa,
    source_pointers * points,
    exec::group::match) noexcept {
    for(auto & a : aa.accessors()) {
      auto & p = points->emplace_back();
      std::size_t local_offset = 0;
      for(auto & ptr : a.span()) {
        const auto [owner, remote_offset] = data::copy_engine::unmake(ptr);
        p[owner].emplace_back(local_offset, remote_offset);
        ++local_offset;
      }
    } // for
  }

  static void cnx_size(const std::vector<index_color> * vic,
    IndexSpace is,
    resize::Field::accessor<wo> a,
    exec::group::match,
    exec::mapping::point us) noexcept {
    a->set((*vic)[us.local().index].cnx_allocs[is]);
  }

  static void get_cnx_size(std::vector<index_color> * vic,
    std::size_t is,
    resize::Field::accessor<ro> a,
    exec::group::match,
    exec::mapping::point us) noexcept {
    (*vic)[us.local().index].cnx_allocs[is] = a->get();
  }

  // resize ragged fields storing communication graph for ghosts
  static void cgraph_size(const std::vector<index_color> * vic,
    resize::Field::accessor<wo> a,
    exec::group::match,
    exec::mapping::point us) noexcept {
    a->set((*vic)[us.local().index].ghosts().size());
  } // cgraph_size

  // resize ragged fields storing communication graph for shared
  static void cgraph_shared_size(const std::vector<index_color> * vic,
    resize::Field::accessor<wo> a,
    exec::group::match,
    exec::mapping::point us) noexcept {
    util::id count = 0;
    for(auto & p : (*vic)[us.local().index].peers) {
      count += p.second.shared.size();
    }
    a->set(count);
  } // cgraph_shared_size

  template<typename T, PrivilegeCount N>
  struct ragged_impl {

    using fa = typename field<T,
      data::ragged>::template accessor1<privilege_ghost_repeat<ro, na, N>>;

    using fm_rw = typename field<T,
      data::ragged>::template mutator1<privilege_ghost_repeat<ro, rw, N>>;

    using cga = field<util::id, data::ragged>::accessor<ro>;

    static void
    start(fa v, cga, cga cgraph_shared, data::buffers::Start mv) noexcept {
      send(v, cgraph_shared, true, mv);
    } // start

    static int xfer(fm_rw g,
      cga cgraph,
      cga cgraph_shared,
      data::buffers::Transfer mv) noexcept {
      g.maybe_reserve();

      // find the number of send buffers
      int p = cgraph_shared.size();
      for(auto pg : cgraph) { // over peers
        if(!pg.empty())
          data::buffers::ragged::read(g, mv[p], pg);
        ++p;
      }

      // resume transfer if data was not fully packed during start
      return send(g, cgraph_shared, false, mv);
    } // xfer

  private:
    template<typename F, typename B>
    static bool send(F f, cga cgraph_shared, bool first, B mv) {
      int p = 0;
      bool sent = false;
      for(auto pg : cgraph_shared) { // over peers
        if(!pg.empty()) {
          auto b = data::buffers::ragged{mv[p], first};
          for(auto & ent : pg) { // send data on shared entities
            if(!b(f, ent, sent))
              return sent; // if no more data can be packed, stop sending, will
                           // be packed by xfer
          }
        }
        ++p;
      }
      return sent;
    } // send

  }; // struct ragged_impl

  /*!
    This method computes the bounding box from cell vertices.
    It allows computing bbox for owned/shared/ghost part
    through the template parameter EL. This method can be used
    as a task to obtain the bounding box of a mesh topology instance.

    \tparam C  Index space for cells
    \tparam EL Entity list (owned/shared/ghost) enum type
    \tparam V  Index space for vertices
    \param  mesh Mesh accessor
    \param  coords Coordinate field accessor
    \return a \c util::BBox with the bounding box of the mesh.
   */
  template<auto C, auto EL, auto V, typename M, typename F>
  static auto bounding_box(M mesh, F coords) {
    const auto D = F::value_type::size();
    auto box = flecsi::util::BBox<D>::empty();
    for(auto c : mesh.template special_entities<C, EL>()) {
      for(auto v : mesh.template entities<V>(c)) {
        box += coords[v];
      }
    }
    return box;
  }
}; // struct unstructured_base

namespace unstructured_impl {
/// \cond core
/*!
  Initialize a connectivity using the coloring. This method uses
  from-to nomenclature, e.g., 'from' cells to 'vertices' initializes the
  cell index space connectivity to the vertices index space.

  @tparam NF    Number of privileges for connectivity field.
  @param  mconn A multi-accessor to the connectivity field.
  @param  connectivities
  \ingroup unstructured
 */
template<PrivilegeCount NF>
void
init_connectivity(
  data::multi<field<util::id, data::ragged>::mutator1<privilege_repeat<wo, NF>>>
    mconn,
  std::vector<util::crs> const & connectivities,
  exec::group::match) noexcept {

  auto cnxs = connectivities.begin();
  for(auto & x2y : mconn.accessors()) {
    auto const & cnx = *cnxs++;
    util::id off{0};

    for(const auto r : cnx) {
      x2y[off++].assign(r.begin(), r.end());
    } // for
  } // for
}
/// \endcond
} // namespace unstructured_impl

} // namespace topo

template<>
struct util::serial::traits<topo::unstructured_impl::peer_entities> {
  using type = topo::unstructured_impl::peer_entities;
  static void put(auto w, const type & c) {
    w(c.shared);
    w(c.ghost);
  }
  static type get(scan s) {
    return type{s, s};
  }
};

template<>
struct util::serial::traits<topo::unstructured_impl::index_color> {
  using type = topo::unstructured_impl::index_color;
  static void put(auto w, const type & c) {
    w(c.entities);
    w(c.peers);
    w(c.cnx_allocs);
  }
  static type get(scan s) {
    return type{s, s, s};
  }
};

template<>
struct util::serial::traits<topo::unstructured_base::coloring::index_space> {
  using type = topo::unstructured_base::coloring::index_space;
  static void put(auto w, const type & c) {
    w(c.peers);
    w(c.partitions);
    w(c.colors);
    w(c.num_intervals);
  }
  static type get(scan s) {
    std::vector<std::vector<Color>> peers = s;
    std::vector<std::size_t> partitions = s;
    std::vector<topo::unstructured_base::index_color> colors = s;
    std::vector<std::size_t> num_intervals = s;
    return type{peers, partitions, colors, num_intervals};
  }
};

template<>
struct util::serial::traits<topo::unstructured_base::coloring> {
  using type = topo::unstructured_base::coloring;
  static void put(auto w, const type & c) {
    w(c.colors);
    w(c.idx_spaces);
    w(c.color_peers);
  }
  static type get(scan s) {
    return type{s, s, s};
  }
};

} // namespace flecsi

#endif
