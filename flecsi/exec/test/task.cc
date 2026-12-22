#include "flecsi/data.hh"
#include "flecsi/execution.hh"
#include "flecsi/util/unit.hh"

using namespace flecsi;

using reduction_type = std::uint64_t;

template<task_attributes_mask_t P, exec::processor T>
constexpr bool
test() {
  static_assert(exec::mask_to_processor_type(P | leaf | inner) == T);
  return true;
}

static_assert(test<loc, exec::processor::loc>());
static_assert(test<toc, exec::processor::toc>());

template<privilege... PP, std::size_t... II>
constexpr void
priv(std::index_sequence<II...>) {
  constexpr auto p = privilege_pack<PP...>;
  static_assert(((get_privilege(II, p) == PP) && ...));
}
template<privilege... PP>
constexpr bool
priv() {
  priv<PP...>(std::make_index_sequence<sizeof...(PP)>());
  return true;
}

static_assert(priv<rw>());
static_assert(priv<wo, rw>());
static_assert(priv<ro, wo, rw>());
static_assert(priv<na, ro, wo, rw>());

template<bool M, bool S, class P, class A, class T>
constexpr bool good =
  std::is_same_v<decltype(exec::detail::protocol<M,
                   S>::template make_parameter<P>(std::declval<A>())),
    T>;
using future_arg = future<int, exec::launch_type_t::index>;

static_assert(good<false, false, long, const int &, long>);
static_assert(good<false, false, const int &, int &, int>);
static_assert(good<true, false, int *, int *&, int *>);
static_assert(
  good<false, false, const future<int> &, future_arg &&, future<int>>);
static_assert(good<false,
  false,
  std::tuple<const int &>,
  std::tuple<int &> &,
  std::tuple<int>>);
static_assert(good<false,
  false,
  std::tuple<const int, future<int>>,
  std::tuple<int, future_arg> &&,
  std::tuple<int, future<int>>>);
static_assert(good<false,
  false,
  std::vector<std::tuple<const int &>>,
  std::vector<std::tuple<int &>> &&,
  std::vector<std::tuple<int>>>);

static_assert(good<true, true, int &&, int &&, int &&>);
static_assert(good<false,
  true,
  const std::exception &,
  std::logic_error &,
  std::logic_error &>);
static_assert(good<false, true, const int &, int &, int &>);
static_assert(good<false, true, long, const int &, const int &>);
static_assert(good<false, true, const long &, const int &, long>);
static_assert(
  good<false, true, const future<int> &, future_arg &&, future<int>>);
static_assert(good<false,
  true,
  std::tuple<const int, future<int>>,
  std::tuple<int, future_arg> &&,
  std::tuple<int &&, future<int>>>);
static_assert(good<false,
  true,
  std::tuple<int, const long &>,
  std::tuple<int, int> &&,
  std::tuple<int &&, long>>);
static_assert(good<false,
  true,
  std::vector<std::tuple<const int &>>,
  std::vector<std::tuple<int &>> &&,
  std::vector<std::tuple<int &>> &&>);
static_assert(good<false,
  true,
  std::vector<std::tuple<const long &>>,
  std::vector<std::tuple<int &>> &&,
  std::vector<std::tuple<long>>>);
static_assert(good<false,
  true,
  const std::vector<std::tuple<const int &>> &,
  std::vector<std::tuple<int &>> &&,
  std::vector<std::tuple<const int &>>>);

static_assert(good<false,
  false,
  std::array<std::tuple<const int &>, 3>,
  std::array<std::tuple<int &>, 3> &&,
  std::array<std::tuple<int>, 3>>);
static_assert(good<false,
  false,
  std::array<std::tuple<int, future<int>>, 2>,
  std::array<std::tuple<int, future_arg>, 2> &&,
  std::array<std::tuple<int, future<int>>, 2>>);
static_assert(good<true,
  true,
  std::array<std::tuple<const int &>, 3>,
  std::array<std::tuple<int &>, 3> &&,
  std::array<std::tuple<int &>, 3> &&>);
static_assert(good<true,
  true,
  const std::array<std::tuple<const int &>, 2> &,
  std::array<std::tuple<int &>, 2> &&,
  std::array<std::tuple<const int &>, 2>>);

// ---------------
namespace hydro {

template<typename TYPE>
void
simple(TYPE arg) noexcept {
  flog(info) << "arg(" << arg << ")\n";
} // simple

struct move {
  static void task(auto, const std::unique_ptr<int> &) noexcept = delete;
};
template<>
void
move::task(exec::cpu c, const std::unique_ptr<int> &) noexcept {
  std::cerr << "moveTask: " << c.launch().index << '/' << c.launch().size
            << '\n';
}

template<class T, class F>
void
seq(const T & s, F f) noexcept {
  [&](auto && log) {
    bool first = true;
    for(auto & x : s) {
      if(first)
        first = false;
      else
        log << ',';
      log << f(x);
    }
    log << ")\n";
  }(flog_info("s(")); // keep temporary alive throughout
}

} // namespace hydro

namespace {
struct synch : exec::synchronous {
  static int task(const short & s, // check argument conversions
    std::tuple<int> i,
    const Color * cp,
    const Color & cc,
    const std::atomic<int> & /* immovable */,
    std::vector<long>,
    std::vector<std::tuple<const long &>>) noexcept {
    return s - std::get<0>(i) + (cp != &cc);
  }
};

void
pm(exec::point_mutex::lease) noexcept {}
void
half_mpi(exec::cpu s,
  comm::ref c,
  int * fail,
  exec::launch_domain,
  exec::point_mutex::lease) noexcept {
  if(util::mpi::size(c) - s.launch().size)
    ++*fail;
  if(util::mpi::rank(c) - s.launch().index)
    ++*fail;
}

int
vb(const std::vector<bool> &,
  const std::vector<long> &,
  const std::vector<std::unique_ptr<const int>> & u) noexcept {
  UNIT() {
    ASSERT_FALSE(u.empty());
    EXPECT_EQ(*u.front(), 3);
  };
}

Color
over(exec::group::match,
  exec::mapping::point p,
  exec::launch_domain,
  std::shared_ptr<int> sp) noexcept {
  flog_assert(sp, "moved");
  auto & t = p.local();
  return 2 * t.index - t.size + 1 + !t.index;
}

[[maybe_unused]] int
block_on_group(exec::cpu s,
  exec::group::match,
  exec::mapping::point p,
  std::vector<int> ranks,
  exec::launch_domain d) noexcept {
  UNIT("TASK") {
    const auto i = s.launch().index;
    const util::equal_map m(d.size_, ranks.size());
    const auto idx = m.bin(i);
    ASSERT_LT(idx, ranks.size());
    EXPECT_EQ(run::context::instance().process(), Color(ranks[idx]));
    EXPECT_EQ(p.local().size, m[idx].size());
    EXPECT_EQ(p.local().index, i - m(idx));
  };
}

// Point task i must run on world rank ranks[i].
// An empty optional group is fine as long as a real group is also present.
[[maybe_unused]] int
on_ranks(exec::cpu s,
  exec::group::match,
  std::optional<exec::group::match>,
  std::vector<int> ranks,
  exec::launch_domain) noexcept {
  UNIT("TASK") {
    const auto i = s.launch().index;
    ASSERT_LT(i, ranks.size());
    EXPECT_EQ(run::context::instance().process(), Color(ranks[i]));
  };
}

// group::concurrent supported only with Legion commit 01044fba

int
index_task(const flecsi::runtime * r, exec::launch_domain) noexcept {
  UNIT("TASK") {
    flog(info) << "processes: " << r->processes() << std::endl;
    flog(info) << "process: " << r->process() << std::endl;
    // flog(info)
    // << "colors: " << colors() << std::endl; flog(info) << "color: " <<
    // color()
    // << std::endl;

    EXPECT_LT(r->process(), r->processes());
    EXPECT_GE(r->process(), 0u);
    // EXPECT_LT(color(), domain.size());
    // EXPECT_GE(color(), 0u);
    // EXPECT_EQ(colors(), domain.size());
  };
}
} // namespace

void
init_array(exec::cpu s,
  std::vector<std::tuple<const field<reduction_type>::accessor<wo> &>>
    v) noexcept {
  flog_assert(v.size() == 1, "wrong accessor count");
  int i = 0;
  for(auto & vv : std::get<0>(v.front()).span()) {
    vv = s.launch().index + i++;
  }
}
void
init(std::array<field<reduction_type>::accessor<wo>, 1> v) noexcept {
  for(auto & vv : v[0].span()) {
    vv = 0;
  }
}
int
check(field<reduction_type>::accessor<ro> v, const int np) noexcept {
  UNIT("TASK") {
    for(util::id i = 0; i < v.span().size(); ++i) {
      reduction_type n = np - 1 + i;
      reduction_type t = n * (n + 1) - (i - 1) * i;
      EXPECT_EQ(v[i], t);
    }
  };
}
void
reduction(std::tuple<const field<reduction_type>::accessor<ro>,
  field<reduction_type>::reduction<flecsi::exec::fold::sum>> t) noexcept {
  auto & [v, r] = t;
  assert(v.span().size() == r.span().size());
  for(util::id i = 0; i < v.span().size(); ++i) {
    r[i](v[i]);
  }
} // reduce_task

using arr = topo::array<void>;
const field<reduction_type>::definition<arr> arr_f;

const field<reduction_type>::definition<topo::global> gl_arr_f;
const field<int, data::particle>::definition<topo::global> gpart;

void
gpinit(field<int, data::particle>::mutator<wo> m) noexcept {
  m.insert(17);
}
int
gpuse(field<int, data::particle>::accessor<ro> a,
  exec::launch_domain) noexcept {
  return std::accumulate(a.begin(), a.end(), 0);
}

namespace user_types {

const field<int>::definition<arr> int_field;
const field<double>::definition<arr> double_field;

constexpr int test_int = sizeof(int);
constexpr double test_double = sizeof(double);

struct type_with_accessors : data::params_tag {
  field<int>::accessor<wo> fa1;
  field<double>::accessor<wo> fa2;

  type_with_accessors(decltype(fa1) fa1, decltype(fa2) fa2)
    : fa1(fa1), fa2(fa2) {}

  auto flecsi_params() {
    return std::tie(fa1, fa2);
  }

  void update_members(int test_int, double test_double) const {
    fa1[0] = test_int;
    fa2[0] = test_double;
  }
};

void
set_field_values(type_with_accessors instance) noexcept {
  instance.update_members(test_int, test_double);
}

int
get_field_values(type_with_accessors instance) noexcept {
  UNIT() {
    ASSERT_EQ(instance.fa1[0], test_int);
    ASSERT_EQ(instance.fa2[0], test_double);
  };
}

struct type_with_references : data::arg_tag {
  using topo_t = arr::topology;
  topo_t & topo1;
  topo_t & topo2;

  type_with_references(topo_t & topo1, topo_t & topo2)
    : topo1(topo1), topo2(topo2) {}

  auto flecsi_arg() const {
    return std::tuple(
      user_types::int_field(topo1), user_types::double_field(topo2));
  }
};

void
set_values(std::tuple<field<int>::accessor<wo>, field<double>::accessor<wo>>
    aa) noexcept {
  auto & [fa1, fa2] = aa;
  fa1[0] = test_int;
  fa2[0] = test_double;
}

int
get_values(std::tuple<field<int>::accessor<ro>, field<double>::accessor<ro>>
    aa) noexcept {
  UNIT() {
    auto & [fa1, fa2] = aa;
    EXPECT_EQ(fa1[0], test_int);
    EXPECT_EQ(fa2[0], test_double);
  };
}

} // namespace user_types

int
var(const std::variant<field<int>::accessor<ro>,
      field<double>::accessor<ro>,
      const int *> & v,
  const std::optional<field<int>::accessor<ro>> & o1,
  std::optional<field<double>::accessor<ro>> o2) noexcept {
  return std::visit(
    [&o1, &o2](const auto & a) {
      UNIT() {
        EXPECT_EQ(a[0], sizeof a[0]);
        EXPECT_FALSE(o1);
        ASSERT_TRUE(o2);
        EXPECT_EQ((*o2)[0], sizeof(*o2)[0]);
      };
    },
    v);
}

bool
id(bool b) noexcept {
  return b;
}

int
predicated_task() noexcept {
  return 5;
}

int
task_driver(scheduler & s) {
  UNIT() {
    auto np = s.runtime().processes();
    {
      auto & c = run::context::instance();
      flog(info) << "task depth: " << c.task_depth() << std::endl;
      EXPECT_EQ(c.task_depth(), 0);

      auto process = c.process();
      auto processes = c.processes();

      EXPECT_EQ(processes, 4u);
      EXPECT_LT(process, processes);
    }

    s.execute<hydro::simple<float>>(6.2);
    s.execute<hydro::simple<double>>(5.3);
    s.execute<hydro::simple<const float &>>(4.4);
    s.execute<hydro::simple<const double &>>(3.5);
    using V = std::vector<std::string>;
    const auto d = [n = 5](const std::string & s) { return s.substr(n); };
    s.execute<hydro::seq<V, decltype(d)>>(
      V{"It's Elementary", "Dear, Dear Data"}, d);

    {
      exec::point_mutex mut;
      int fail = 0;
      s.execute<half_mpi>(
         exec::on, comm::world(), &fail, exec::launch_domain{np}, mut)
        .wait();
      EXPECT_EQ(fail, 0);
      s.execute<pm>(mut); // size inherited from half_mpi
    }
    EXPECT_EQ(s.test<synch>(1,
                util::convert([] { return 1; }),
                &np,
                // This is incompatible with libc++ at least through 23.1.0:
                util::convert([&]() -> Color & { return np; }),
                std::atomic<int>(),
                std::vector<int>(),
                std::vector<std::tuple<int>>()),
      0);

    {
      std::vector<std::unique_ptr<int>> u;
      u.push_back(std::make_unique<int>(3));
      EXPECT_EQ(
        s.test<vb>(std::vector<bool>(1), std::vector<int>(), std::move(u)), 0);
    }

    const exec::launch_domain extra{
      np + 4 * ((FLECSI_BACKEND != FLECSI_BACKEND_mpi) &&
                 (FLECSI_BACKEND != FLECSI_BACKEND_hpx))};
    EXPECT_EQ((s.reduce<over, exec::fold::sum>(exec::group::world(),
                 exec::mapping::block(),
                 extra,
                 std::make_shared<int>()))
                .get(),
      np);

    EXPECT_EQ(s.test<index_task>(&s.runtime(), extra), 0);

#if FLECSI_BACKEND == FLECSI_BACKEND_legion
    if(np >= 4) {
      auto world = util::mpi::group::world();
      const auto sub = [&](const std::vector<int> & ranks) {
        MPI_Group g;
        MPI_Group_incl(world, ranks.size(), ranks.data(), &g);
        return exec::group(g);
      };

      const std::vector<int> sparse{3, 1};
      EXPECT_EQ(s.test<on_ranks>(exec::on,
                  sub(sparse),
                  std::nullopt,
                  sparse,
                  exec::launch_domain{Color(sparse.size())}),
        0);

      // More point tasks than group members, on a proper subgroup.
      const auto blocked = [&](const std::vector<int> & ranks, Color n) {
        return s.test<block_on_group>(exec::on,
          sub(ranks),
          exec::mapping::block(),
          ranks,
          exec::launch_domain{n});
      };
      EXPECT_EQ(blocked(sparse, 5), 0);
      EXPECT_EQ(blocked({2, 0}, 3), 0);
    }
#endif

    // Test reduction
    const int vpp = 5;
    // Array of initial values per color
    arr::topology arr_s(s, arr::coloring(np, vpp));
    auto arr_vals = arr_f(arr_s);
    s.execute<init_array>(exec::on, std::vector{std::tuple{arr_vals}});
    // Reduction
    topo::global::topology gl_arr_s(s, vpp);
    auto vals = gl_arr_f(gl_arr_s);
    // Init reduction array to 0
    s.execute<init>(std::array{vals});
    for(int i = 0; i < 2; ++i)
      s.execute<reduction>(std::tuple(arr_vals, vals));
    EXPECT_EQ(s.test<check>(vals, np), 0);
    s.execute<gpinit>(gpart(gl_arr_s));
    EXPECT_EQ((s.reduce<gpuse, exec::fold::sum>(
                 gpart(gl_arr_s), exec::launch_domain{np}))
                .get(),
      17 * np);

    exec::trace t0, t1 = std::move(t0);
    t1.skip();
    for(int i = 0; i < 5; ++i) {
      auto g = t1.make_guard();
      s.execute<hydro::simple<float>>(6.2);
    }

    const float obj = 8.9;
    s.execute<hydro::simple<const float *>>(&obj);
    s.execute<hydro::move>(exec::on, std::make_unique<int>());

    const auto arr_i = user_types::int_field(arr_s);
    const auto arr_d = user_types::double_field(arr_s);
    // params test
    s.execute<user_types::set_field_values>(std::tuple(
      user_types::int_field(arr_s), user_types::double_field(arr_s)));
    EXPECT_EQ(
      s.test<user_types::get_field_values>(std::tuple(arr_i, arr_d)), 0);

    // args test
    user_types::type_with_references type_with_references_instance{
      arr_s, arr_s};
    s.execute<user_types::set_values>(type_with_references_instance);
    EXPECT_EQ(s.test<user_types::get_values>(type_with_references_instance), 0);

    // params and args combined
    s.execute<user_types::set_field_values>(type_with_references_instance);
    EXPECT_EQ(
      s.test<user_types::get_field_values>(type_with_references_instance), 0);

    const auto arr_f =
      [&](std::variant<decltype(arr_i), decltype(arr_d), int *> v) {
        return s.test<var>(
          v, decltype(std::make_optional(arr_i))(), std::make_optional(arr_d));
      };
    EXPECT_EQ(arr_f(arr_i), 0);
    EXPECT_EQ(arr_f(arr_d), 0);

    // Test predicated scheduler with false and true predicates
    EXPECT_EQ(
      s.predicated(s.execute<id>(false)).execute<predicated_task>().get(), 0);
    EXPECT_EQ(
      s.predicated(s.execute<id>(true)).execute<predicated_task>().get(), 5);
  };
} // task_driver

util::unit::driver<task_driver> driver;
