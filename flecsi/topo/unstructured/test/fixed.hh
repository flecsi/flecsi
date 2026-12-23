#ifndef FLECSI_TOPO_UNSTRUCTURED_TEST_FIXED_HH
#define FLECSI_TOPO_UNSTRUCTURED_TEST_FIXED_HH

#include "flecsi/data.hh"
#include "flecsi/execution.hh"
#include "flecsi/topo/unstructured/interface.hh"
#include "flecsi/topo/unstructured/types.hh"
#include "flecsi/util/geometry/point.hh"
#include "simple_definition.hh"

#include <string>
#include <vector>

// 'interface' is defined as a macro on some platforms
#undef interface

struct fixed_mesh
  : flecsi::topo::specialization<flecsi::topo::unstructured, fixed_mesh> {

  /*--------------------------------------------------------------------------*
    Structure
   *--------------------------------------------------------------------------*/

  enum index_space { cells, vertices };
  using index_spaces = has<cells, vertices>;
  using connectivities =
    list<from<cells, to<vertices>>, from<vertices, to<cells>>>;

  enum entity_list { owned, shared, ghost };
  using entity_lists = list<entity<cells, has<owned, shared, ghost>>,
    entity<vertices, has<owned, shared, ghost>>>;

  template<auto>
  static constexpr flecsi::PrivilegeCount privilege_count = 3;

  static const inline flecsi::field<flecsi::util::gid>::definition<fixed_mesh,
    cells>
    cid;
  static const inline flecsi::field<flecsi::util::gid>::definition<fixed_mesh,
    vertices>
    vid;

  using point = flecsi::util::point<double, 2>;
  static const inline flecsi::field<point>::definition<fixed_mesh, vertices>
    coords;

  struct init {
    std::vector<std::vector<flecsi::util::gid>> cid;
    std::vector<std::vector<flecsi::util::gid>> vid;
    std::vector<std::vector<point>> vertex_coords;
    std::vector<flecsi::util::crs> c2v_connectivity;
  };

  static void checkpoint(auto && f) {
    f("cid", cid);
    f("vid", vid);
  }

  /*--------------------------------------------------------------------------*
    Interface
   *--------------------------------------------------------------------------*/

  template<class B>
  struct interface : B {

    auto cells() const {
      return B::template entities<index_space::cells>();
    }
    auto cells(auto s) const {
      return B::template entities<index_space::cells>(s);
    }

    template<typename B::entity_list L>
    auto cells() const {
      return B::template special_entities<index_space::cells, L>();
    }

    template<index_space From>
    auto cells(flecsi::topo::id<From> from) const {
      return B::template entities<index_space::cells>(from);
    }

    auto vertices() const {
      return B::template entities<index_space::vertices>();
    }
    auto vertices(auto s) const {
      return B::template entities<index_space::vertices>(s);
    }

    template<typename B::entity_list L>
    auto vertices() const {
      return B::template special_entities<index_space::vertices, L>();
    }

    template<index_space From>
    auto vertices(flecsi::topo::id<From> from) const {
      return B::template entities<index_space::vertices>(from);
    }

  }; // struct interface

  /*--------------------------------------------------------------------------*
    Coloring
   *--------------------------------------------------------------------------*/

  static coloring color(const flecsi::runtime & r,
    std::string const & filename,
    flecsi::Color ncolors,
    init & fields) {
    using namespace flecsi;
    using namespace flecsi::topo::unstructured_impl;

    coloring c;
    c.colors = ncolors;
    c.idx_spaces.resize(2);

    std::vector<index_space> idx_spaces;
    auto nranks = r.processes();
    auto rank = r.process();
    auto colors_per_rank = ncolors / nranks;
    auto first_color = colors_per_rank * rank;
    auto last_color = colors_per_rank * (rank + 1);

    for(Color clr = first_color; clr < last_color; ++clr) {
      simple_definition sd(std::format("{}.{}", filename, clr));
      fields.cid.push_back(std::move(sd.l2g_cells));
      fields.vid.push_back(std::move(sd.l2g_vertices));
      fields.vertex_coords.push_back(std::move(sd.vertex_coords));
      fields.c2v_connectivity.push_back(std::move(sd.c2v));

      c.idx_spaces[0].colors.push_back(
        {static_cast<util::id>(fields.cid.back().size()),
          std::move(sd.peer_cells),
          // cnx_allocs
          {0, fields.c2v_connectivity.back().values.size()}});

      c.idx_spaces[1].colors.push_back(
        {static_cast<util::id>(fields.vid.back().size()),
          std::move(sd.peer_vertices),
          // cnx_allocs
          {fields.c2v_connectivity.back().values.size(), 0}});

      if(clr == first_color) {
        c.idx_spaces[0].peers = std::move(sd.cell_peers);
        c.idx_spaces[0].partitions = std::move(sd.cell_partitions);
        c.idx_spaces[0].num_intervals = std::move(sd.cell_num_intervals);
        c.idx_spaces[1].peers = std::move(sd.vertex_peers);
        c.idx_spaces[1].partitions = std::move(sd.vertex_partitions);
        c.idx_spaces[1].num_intervals = std::move(sd.vertex_num_intervals);
        c.color_peers = sd.color_peers;
      }
    }
    return c;
  } // color

  /*--------------------------------------------------------------------------*
    Initialization
   *--------------------------------------------------------------------------*/

  static void init_mesh_ids(
    flecsi::data::multi<
      fixed_mesh::accessor<flecsi::ro, flecsi::ro, flecsi::ro>> m,
    flecsi::data::multi<flecsi::field<
      flecsi::util::gid>::accessor<flecsi::wo, flecsi::wo, flecsi::na>> mcid,
    flecsi::data::multi<flecsi::field<
      flecsi::util::gid>::accessor<flecsi::wo, flecsi::wo, flecsi::na>> mvid,
    flecsi::data::multi<
      flecsi::field<point>::accessor<flecsi::wo, flecsi::wo, flecsi::na>>
      mcoords,
    const std::vector<std::vector<flecsi::util::gid>> & cid,
    const std::vector<std::vector<flecsi::util::gid>> & vid,
    const std::vector<std::vector<point>> & coords,
    flecsi::exec::group::match) noexcept {
    const auto ma = m.accessors();
    auto acid = mcid.accessors();
    auto avid = mvid.accessors();
    auto acoords = mcoords.accessors();
    for(unsigned int i = 0; i < m.depth(); ++i) {
      for(auto v : ma[i].vertices()) {
        avid[i][v] = vid[i][v];
        acoords[i][v] = coords[i][v];
      }
      for(auto c : ma[i].cells()) {
        acid[i][c] = cid[i][c];
      }
    }
  } // init_mesh_ids

  static auto get_owned(const base::index_color & ic) {
    using namespace flecsi;
    std::vector<util::id> ownd;
    std::set<util::id> ghst = ic.ghosts();

    for(util::id e = 0; e < ic.entities; ++e) {
      if(!ghst.count(e)) {
        ownd.push_back(e);
      }
    }
    return ownd;
  }

  static auto get_shared(const base::index_color & ic) {
    std::set<flecsi::util::id> shr;
    for(auto & p : ic.peers) {
      shr.insert(p.second.shared.begin(), p.second.shared.end());
    }
    return shr;
  }

  static auto get_exclusive(const base::index_color & ic) {
    const auto ss = get_shared(ic);
    std::vector<flecsi::util::id> ex;
    for(auto o : get_owned(ic))
      if(!ss.count(o))
        ex.push_back(o);
    return ex;
  }

  template<entity_list E>
  static auto get_list(const base::index_color & ic) {
    if constexpr(E == owned) {
      return get_owned(ic);
    }
    else if constexpr(E == shared) {
      return get_shared(ic);
    }
    else {
      static_assert(E == ghost);
      return ic.ghosts();
    }
  }

  template<entity_list E>
  static void allocate_list(flecsi::topo::resize::Field::accessor<flecsi::wo> a,
    const std::vector<base::index_color> * vic,
    flecsi::exec::group::match,
    flecsi::exec::mapping::point us) noexcept {
    a->set(get_list<E>((*vic)[us.local().index]).size());
  }

  template<entity_list E>
  static void populate_list(
    flecsi::field<flecsi::util::id>::accessor<flecsi::wo> a,
    const std::vector<base::index_color> * vic,
    flecsi::exec::group::match,
    flecsi::exec::mapping::point us) noexcept {
    auto elements = get_list<E>((*vic)[us.local().index]);
    std::copy(elements.begin(), elements.end(), a.span().begin());
  }

  template<index_space I, entity_list E>
  static void init_list(flecsi::scheduler & s,
    fixed_mesh::topology & m,
    coloring const & c,
    const flecsi::exec::group & grp,
    const flecsi::exec::mapping & map) {
    using namespace flecsi;
    using namespace topo::unstructured_impl;

    auto & el = m.get_special_entities<I, E>();
    const auto p = &c.idx_spaces[topology::index<I>].colors;

    s.execute<allocate_list<E>>(el.sizes(), p, grp, map);
    el.resize();

    s.execute<populate_list<E>>(m.special_field(el), p, grp, map).wait();
  }

  static void initialize(flecsi::scheduler & s,
    fixed_mesh::topology & m,
    coloring const & c,
    const init & fields) {
    using namespace flecsi;
    auto & c2v = m.get_connectivity<fixed_mesh::cells, fixed_mesh::vertices>();
    auto & v2c = m.get_connectivity<fixed_mesh::vertices, fixed_mesh::cells>();

    const auto grp = exec::group::world();
    const auto blk = exec::mapping::block();
    auto lm = data::launch::make(s, m);
    s.execute<
      topo::unstructured_impl::init_connectivity<privilege_count<cells>>>(
      c2v(lm), fields.c2v_connectivity, grp);

    constexpr PrivilegeCount NPC = privilege_count<index_space::cells>;
    constexpr PrivilegeCount NPV = privilege_count<index_space::vertices>;
    s.execute<topo::unstructured_impl::transpose<NPC, NPV>>(c2v(m), v2c(m));

    init_list<index_space::cells, entity_list::owned>(s, m, c, grp, blk);
    init_list<index_space::cells, entity_list::shared>(s, m, c, grp, blk);
    init_list<index_space::cells, entity_list::ghost>(s, m, c, grp, blk);
    init_list<index_space::vertices, entity_list::owned>(s, m, c, grp, blk);
    init_list<index_space::vertices, entity_list::shared>(s, m, c, grp, blk);
    init_list<index_space::vertices, entity_list::ghost>(s, m, c, grp, blk);

    s.execute<init_mesh_ids>(lm,
      cid(lm),
      vid(lm),
      coords(lm),
      fields.cid,
      fields.vid,
      fields.vertex_coords,
      grp);
  } // initialize
}; // struct fixed_mesh

#endif
