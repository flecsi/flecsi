#include "flecsi/data.hh"
#include "flecsi/execution.hh"
#include "flecsi/io.hh"
#include "flecsi/run/context.hh"
#include "flecsi/topo/narray/test/narray.hh"
#include "flecsi/topo/unstructured/interface.hh"
#include "flecsi/topo/unstructured/test/fixed.hh"
#include "flecsi/util/unit.hh"

using namespace flecsi;
using namespace flecsi::data;

program_option<bool> restart_mode("Test Options",
  "restart",
  "Restart from checkpoint",
  {{option_default, false}, {option_implicit, true}});

program_option<std::string> test_name("Test Options",
  "test-name",
  "Test identifier for unique checkpoint filenames",
  {{option_default, std::string("")}});

inline const field<int, data::dense>::definition<topo::global> gfield;
const field<int, data::single>::definition<topo::index> ifield;
const field<std::pair<int, double>, data::single>::definition<topo::index>
  pair_field;
const field<std::array<double, 3>, data::single>::definition<topo::index>
  array_field;

struct user_topo : topo::specialization<topo::user, user_topo> {};
const field<int>::definition<user_topo> ufield;

using mesh1d = mesh<1>;
using ax = mesh1d::axis;
const field<double>::definition<mesh1d> m_field_1, m_field_2;
const field<int>::definition<mesh1d> m_field_i;
const field<std::size_t>::definition<mesh1d> m_field_s;
const field<int, ragged>::definition<mesh1d> m_field_r1, m_field_r2;
const field<double, sparse>::definition<mesh1d> m_field_sp;

const field<double>::definition<fixed_mesh, fixed_mesh::vertices> dvf;
const field<double>::definition<fixed_mesh, fixed_mesh::cells> dcf;
const field<int, data::ragged>::definition<fixed_mesh, fixed_mesh::cells> rcf;
const field<int, data::ragged>::definition<fixed_mesh, fixed_mesh::vertices>
  rvf;

void
init_global(exec::cpu,
  int v,
  field<int, data::dense>::accessor<wo> gv) noexcept {
  gv[0] = v;
  gv[1] = v - 2;
}

void
init_index(exec::cpu s, field<int, data::single>::accessor<wo> gv) noexcept {
  gv = s.launch().index;
}

void
init_pair_field(exec::cpu s,
  field<std::pair<int, double>, data::single>::accessor<wo> pf) noexcept {
  int i = s.launch().index;
  pf = {i * 10, i * 3.14};
}

void
init_array_field(exec::cpu s,
  field<std::array<double, 3>, data::single>::accessor<wo> af) noexcept {
  int i = s.launch().index;
  af = {i * 1.0, i * 2.0, i * 3.0};
}

void
allocate(topo::resize::Field::accessor<wo> a) noexcept {
  a->set(64);
}

void
init_mesh(exec::cpu s,
  mesh1d::accessor<ro> m,
  field<double>::accessor<wo, na> mf1,
  field<double>::accessor<wo, na> mf2,
  field<int>::accessor<wo, na> mfi,
  field<std::size_t>::accessor<wo, na> mfs,
  field<int, ragged>::mutator<wo, na> mfr1,
  field<int, ragged>::mutator<wo, na> mfr2,
  field<double, sparse>::mutator<wo, na> mfsp) noexcept {
  for(auto i : m.axis<ax::x_axis>().layout.logical()) {
    double val = 100. * s.launch().index + (int)i;
    mf1[i] = val;
    mf2[i] = val + 1000.;
    mfi[i] = val + 2000;
    mfs[i] = val + 3000;
    int r1size = (i & 1) + 2;
    mfr1[i].resize(r1size);
    for(int j = 0; j < r1size; ++j) {
      mfr1[i][j] = val + 4000 + 20 * j;
    }
    int r2size = r1size ^ 1;
    mfr2[i].resize(r2size);
    for(int j = 0; j < r2size; ++j) {
      mfr2[i][j] = val + 5000 + 20 * j;
    }
    // insert keys in descending order to exercise sorting
    int spsize = i % 3 + 1;
    for(int j = spsize; j--;) {
      mfsp[i].try_emplace(i + 10 * j, val + 6000 + 20 * j);
    }
  }
}

void
unstructured_init_df(exec::cpu s,
  fixed_mesh::accessor<ro, ro, na> m,
  field<double>::accessor<wo, wo, na> mf,
  bool is_cell) noexcept {
  if(is_cell) {
    for(auto c : m.cells<fixed_mesh::owned>()) {
      mf[c] = 100. * s.launch().index + (int)c;
    }
  }
  else {
    for(auto v : m.vertices<fixed_mesh::owned>()) {
      mf[v] = 200. * s.launch().index + (int)v;
    }
  }
}

void
unstructured_allocate_field(exec::cpu,
  fixed_mesh::accessor<ro, ro, na> m,
  topo::resize::Field::accessor<wo> a,
  bool is_cell) noexcept {
  a->set(3 * (is_cell ? m.cells().size() : m.vertices().size()));
}

void
unstructured_init_rf(exec::cpu,
  fixed_mesh::accessor<ro, ro, ro> m,
  field<util::gid>::accessor<ro, ro, ro> vids,
  field<int, data::ragged>::mutator<wo, wo, na> tf,
  bool is_cell) noexcept {
  int sz = 3;
  if(is_cell) {
    for(auto c : m.cells<fixed_mesh::owned>()) {
      tf[c].resize(sz);
      for(int i = 0; i < sz; ++i)
        tf[c][i] = (int)(vids[c] * 10000 + i);
    }
  }
  else {
    for(auto v : m.vertices<fixed_mesh::owned>()) {
      tf[v].resize(sz);
      for(int i = 0; i < sz; ++i)
        tf[v][i] = (int)(vids[v] * 10000 + i);
    }
  }
}

int
check_global(field<int, data::dense>::accessor<ro> gv) noexcept {
  UNIT("TASK") {
    ASSERT_EQ(gv[0], 42);
    ASSERT_EQ(gv[1], 40);
  };
  return 0;
}

void
init_user(exec::cpu s, field<int>::accessor<wo> u) noexcept {
  const int c = s.launch().index;
  for(int i = 0; i < int(u.span().size()); ++i)
    u[i] = 100 * c + i;
}

int
check_user(exec::cpu s, field<int>::accessor<ro> u) noexcept {
  UNIT("TASK") {
    const int c = s.launch().index;
    ASSERT_EQ(u.span().size(), std::size_t(c + 1));
    for(int i = 0; i < int(u.span().size()); ++i)
      EXPECT_EQ(u[i], 100 * c + i);
  };
  return 0;
}

int
check_index(exec::cpu s, field<int, data::single>::accessor<ro> gv) noexcept {
  UNIT("TASK") {
    ASSERT_EQ(gv, s.launch().index);
  };
  return 0;
}

int
check_pair_field(exec::cpu s,
  field<std::pair<int, double>, data::single>::accessor<ro> pf) noexcept {
  UNIT("TASK") {
    int i = s.launch().index;
    const auto & p = pf.get();
    ASSERT_EQ(p.first, i * 10);
    ASSERT_EQ(p.second, i * 3.14);
  };
  return 0;
}

int
check_array_field(exec::cpu s,
  field<std::array<double, 3>, data::single>::accessor<ro> af) noexcept {
  UNIT("TASK") {
    int i = s.launch().index;
    const auto & arr = af.get();
    ASSERT_EQ(arr[0], i * 1.0);
    ASSERT_EQ(arr[1], i * 2.0);
    ASSERT_EQ(arr[2], i * 3.0);
  };
  return 0;
}

int
check_mesh(exec::cpu s,
  mesh1d::accessor<ro> m,
  field<double>::accessor<ro, na> mf1,
  field<double>::accessor<ro, na> mf2,
  field<int>::accessor<ro, na> mfi,
  field<std::size_t>::accessor<ro, na> mfs,
  field<int, ragged>::accessor<ro, na> mfr1,
  field<int, ragged>::accessor<ro, na> mfr2,
  field<double, sparse>::accessor<ro, na> mfsp) noexcept {
  UNIT("TASK") {
    ASSERT_GT(m.axis<ax::x_axis>().layout.logical().size(), 0);
    for(auto i : m.axis<ax::x_axis>().layout.logical()) {
      double val = 100. * s.launch().index + (int)i;
      ASSERT_EQ(mf1[i], val);
      ASSERT_EQ(mf2[i], val + 1000.);
      ASSERT_EQ(mfi[i], val + 2000);
      ASSERT_EQ(mfs[i], val + 3000);
      int r1size = (i & 1) + 2;
      ASSERT_EQ(mfr1[i].size(), r1size);
      for(int j = 0; j < r1size; ++j) {
        ASSERT_EQ(mfr1[i][j], val + 4000 + 20 * j);
      }
      int r2size = r1size ^ 1;
      ASSERT_EQ(mfr2[i].size(), r2size);
      for(int j = 0; j < r2size; ++j) {
        ASSERT_EQ(mfr2[i][j], val + 5000 + 20 * j);
      }
      int spsize = i % 3 + 1;
      const auto sprow = mfsp.get_base()[i];
      ASSERT_EQ(sprow.size(), spsize);
      for(int j = 0; j < spsize; ++j) {
        ASSERT_EQ(sprow[j].first, i + 10 * j);
        ASSERT_EQ(sprow[j].second, val + 6000 + 20 * j);
        ASSERT_EQ(mfsp[i](i + 10 * j), val + 6000 + 20 * j);
      }
    }
  };
  return 0;
}

int
check_unstructured_df(exec::cpu s,
  fixed_mesh::accessor<ro, ro, na> m,
  fixed_mesh::accessor<ro, ro, na> m_ref,
  field<double>::accessor<ro, ro, na> mf,
  bool is_cell) noexcept {
  UNIT() {
    if(is_cell) {
      EXPECT_GT(m.cells<fixed_mesh::owned>().size(), 0);
      EXPECT_EQ(m.cells<fixed_mesh::owned>().size(),
        m_ref.cells<fixed_mesh::owned>().size());
      for(auto c : m.cells<fixed_mesh::owned>()) {
        flog(info) << "cell: " << mf[c] << ", "
                   << 100. * s.launch().index + (int)c << "\n";
        EXPECT_EQ(mf[c], 100. * s.launch().index + (int)c);
      }
    }
    else {
      EXPECT_GT(m.vertices<fixed_mesh::owned>().size(), 0);
      EXPECT_EQ(m.vertices<fixed_mesh::owned>().size(),
        m_ref.vertices<fixed_mesh::owned>().size());
      for(auto v : m.vertices<fixed_mesh::owned>()) {
        flog(info) << "vert: " << mf[v] << ", "
                   << 200. * s.launch().index + (int)v << "\n";
        EXPECT_EQ(mf[v], 200. * s.launch().index + (int)v);
      }
    }
  };
}

int
check_unstructured_rf(exec::cpu,
  fixed_mesh::accessor<ro, ro, na> m,
  field<util::gid>::accessor<ro, ro, na> vids,
  field<int, data::ragged>::accessor<ro, ro, na> tf,
  bool is_cell) noexcept {
  UNIT() {
    int sz = 3;
    if(is_cell) {
      ASSERT_GT(m.cells<fixed_mesh::owned>().size(), 0);
      for(auto c : m.cells<fixed_mesh::owned>()) {
        ASSERT_EQ(tf[c].size(), sz);
        for(int i = 0; i < sz; ++i)
          ASSERT_EQ(tf[c][i], (int)(vids[c] * 10000 + i));
      }
    }
    else {
      ASSERT_GT(m.vertices<fixed_mesh::owned>().size(), 0);
      for(auto v : m.vertices<fixed_mesh::owned>()) {
        ASSERT_EQ(tf[v].size(), sz);
        for(int i = 0; i < sz; ++i)
          ASSERT_EQ(tf[v][i], (int)(vids[v] * 10000 + i));
      }
    }
  };
}

template<fixed_mesh::index_space space>
int
check_unstructured_connectivity(exec::cpu,
  fixed_mesh::accessor<ro, ro, na> m,
  topo::connect_field::accessor<ro, ro, na> cnx,
  topo::connect_field::accessor<ro, ro, na> cnx_ref) noexcept {
  UNIT() {
    auto entities = [&]() -> decltype(auto) {
      if constexpr(space == fixed_mesh::cells)
        return m.cells<fixed_mesh::owned>();
      else
        return m.vertices<fixed_mesh::owned>();
    }();

    for(auto entity : entities) {
      auto it = cnx_ref[entity].begin();
      for(auto e : cnx[entity]) {
        ASSERT_EQ(e, *it++);
      }
    }
  };
}

void
init_narray(scheduler & s, mesh1d::ptr & m) {
  mesh1d::gcoord indices{64};
  Color colors{4};
  mesh1d::index_definition idef;
  idef.axes = mesh1d::base::make_axes(colors, indices);
  s.allocate(m, mesh1d::color(idef));

  const auto alloc = [&](auto r) {
    r.get_elements().resize_with(
      [&s](topo::resize::FieldReference sz) { s.execute<allocate>(sz); });
  };

  alloc(m_field_r1(*m));
  alloc(m_field_r2(*m));
  alloc(m_field_sp(*m));

  s.execute<init_mesh>(exec::on,
    *m,
    m_field_1(*m),
    m_field_2(*m),
    m_field_i(*m),
    m_field_s(*m),
    m_field_r1(*m),
    m_field_r2(*m),
    m_field_sp(*m));
}

void
init_unstructured(scheduler & s, fixed_mesh::ptr & um) {
  fixed_mesh::init fields;
  s.allocate(
    um, fixed_mesh::color(s.runtime(), "simple-4x4.fixed", 4, fields), fields);

  const auto alloc = [&](auto r, bool is_cell) {
    r.get_elements().resize_with([&](topo::resize::FieldReference sz) {
      s.execute<unstructured_allocate_field>(exec::on, *um, sz, is_cell);
    });
  };

  alloc(rcf(*um), true);
  alloc(rvf(*um), false);

  s.execute<unstructured_init_df>(exec::on, *um, dvf(*um), false);
  s.execute<unstructured_init_df>(exec::on, *um, dcf(*um), true);
  s.execute<unstructured_init_rf>(
    exec::on, *um, fixed_mesh::vid(*um), rvf(*um), false);
  s.execute<unstructured_init_rf>(
    exec::on, *um, fixed_mesh::cid(*um), rcf(*um), true);
}

int
check_narray(scheduler & s, mesh1d::ptr & m) {
  UNIT() {
    EXPECT_EQ(s.test<check_mesh>(exec::on,
                *m,
                m_field_1(*m),
                m_field_2(*m),
                m_field_i(*m),
                m_field_s(*m),
                m_field_r1(*m),
                m_field_r2(*m),
                m_field_sp(*m)),
      0);
  };
}

int
check_unstructured(scheduler & s, fixed_mesh::ptr & um) {
  UNIT() {
    fixed_mesh::ptr umref;
    {
      fixed_mesh::init fields;
      s.allocate(umref,
        fixed_mesh::color(s.runtime(), "simple-4x4.fixed", 4, fields),
        fields);
    }

    EXPECT_EQ(
      s.test<check_unstructured_df>(exec::on, *um, *umref, dvf(*um), false), 0);
    EXPECT_EQ(
      s.test<check_unstructured_df>(exec::on, *um, *umref, dcf(*um), true), 0);
    EXPECT_EQ(s.test<check_unstructured_rf>(
                exec::on, *um, fixed_mesh::vid(*um), rvf(*um), false),
      0);
    EXPECT_EQ(s.test<check_unstructured_rf>(
                exec::on, *um, fixed_mesh::cid(*um), rcf(*um), true),
      0);

    auto & c2v =
      um->get_connectivity<fixed_mesh::cells, fixed_mesh::vertices>();
    auto & v2c =
      um->get_connectivity<fixed_mesh::vertices, fixed_mesh::cells>();
    EXPECT_EQ(s.test<check_unstructured_connectivity<fixed_mesh::cells>>(
                exec::on, *um, c2v(*um), c2v(*umref)),
      0);
    EXPECT_EQ(s.test<check_unstructured_connectivity<fixed_mesh::vertices>>(
                exec::on, *um, v2c(*um), v2c(*umref)),
      0);
  };
}

int
checkpoint_restart_driver(scheduler & s) {
  UNIT() {
    constexpr bool Attach = false;
    auto base_name = std::string{"hdf5_restart_all"};
    if(!test_name.value().empty()) {
      base_name += "_" + test_name.value();
    }
    auto filename = base_name + (Attach ? "_w" : "_wo") + ".dat";
    auto num_files = 2; // FLECSI_BACKEND == FLECSI_BACKEND_legion ? 1 : 2;
    auto sim_init = std::to_string(s.runtime().process());

    io::manifest m;
    topo::global::ptr gtopo;
    topo::index::ptr itopo;
    user_topo::ptr utopo;
    mesh1d::ptr m1;
    fixed_mesh::ptr um;
    std::string sim_data;

    if(!restart_mode.value()) {
      s.allocate(gtopo, 2);
      s.execute<init_global>(exec::on, 42, gfield(*gtopo));

      s.allocate(itopo, s.runtime().processes());
      s.execute<init_index>(exec::on, ifield(*itopo));
      s.execute<init_pair_field>(exec::on, pair_field(*itopo));
      s.execute<init_array_field>(exec::on, array_field(*itopo));

      // color-dependent sizes, so the coloring must be restored exactly
      topo::user_base::coloring uc(s.runtime().processes());
      for(std::size_t i = 0; i < uc.size(); ++i)
        uc[i] = i + 1;
      s.allocate(utopo, uc);
      s.execute<init_user>(exec::on, ufield(*utopo));

      init_narray(s, m1);
      init_unstructured(s, um);

      sim_data = sim_init;
    }

    m.add(sim_data);
    m.add(gtopo).add(gfield);
    m.add(itopo).add(ifield).add(pair_field).add(array_field);
    m.add(utopo, "user").add(ufield);
    m.add(m1)
      .add(m_field_1)
      .add(m_field_2)
      .add<m_field_i>()
      .add(m_field_s)
      .add(m_field_r1, "ragged1")
      .add(m_field_r2, "ragged2")
      .add(m_field_sp, "sparse");
    m.add(um, "unstructured").add(dvf).add(dcf).add(rcf).add(rvf);

    const auto cp = [&](auto w) {
      m.checkpoint<w.value>(
        s, io::checkpoint_file::open<w.value>(filename, num_files));
    };
    if(!restart_mode.value()) {
      cp(std::true_type());
    }
    else {
      cp(std::false_type());

      EXPECT_EQ(s.test<check_global>(gfield(*gtopo)), 0);
      EXPECT_EQ(s.test<check_index>(exec::on, ifield(*itopo)), 0);
      EXPECT_EQ(s.test<check_pair_field>(exec::on, pair_field(*itopo)), 0);
      EXPECT_EQ(s.test<check_array_field>(exec::on, array_field(*itopo)), 0);
      EXPECT_EQ(s.test<check_user>(exec::on, ufield(*utopo)), 0);
      EXPECT_EQ(check_narray(s, m1), 0);
      EXPECT_EQ(check_unstructured(s, um), 0);
      EXPECT_EQ(sim_data, sim_init);
    }
  };
}

util::unit::driver<checkpoint_restart_driver> driver;
