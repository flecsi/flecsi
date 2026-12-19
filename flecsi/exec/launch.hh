// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_EXEC_LAUNCH_HH
#define FLECSI_EXEC_LAUNCH_HH

#include "flecsi/data/field.hh"
#include "flecsi/exec/future.hh"
#include "flecsi/exec/kernel.hh"
#include "flecsi/exec/task_attributes.hh"
#include "flecsi/util/annotation.hh"
#include "flecsi/util/color_map.hh"
#include "flecsi/util/function_traits.hh"
#include "flecsi/util/mpi.hh"

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace flecsi {
namespace exec {
/// \addtogroup execution
/// \{
namespace detail {
// We care about value category, so we want to use perfect forwarding.
// However, such a template is a better match for some arguments than any
// single non-template overload, so we use SFINAE to detect that we have
// no replacement defined for an argument.
// XREF: more specializations in accessor.hh
template<class, class = void>
struct task_param {};
// A is what the user gives us when calling execute(), P is what the user
// defined function/task expects. P may not be the same as A, for example, user
// pass a field_reference as an argument to execute() but the task expects an
// data accessor as its formal parameter. For instance, replace_argument
// replaces a field_reference with an accessor. This is done through various
// specialization of the exec::detail::task_param<> template.
template<class P, class A, class V = void> // A is a reference type
struct replace_argument {
  static_assert(!std::is_void_v<V>,
    "mismatch between task parameter and argument");
};
// Allow specialization as well as use of convert_tag:
template<class T>
struct must_convert
  : std::integral_constant<bool, std::is_base_of_v<data::convert_tag, T>> {};
template<class P, class A>
struct replace_argument<P,
  A,
  std::enable_if_t<!must_convert<std::remove_cvref_t<A>>::value>> {
  static constexpr bool special = false;
  static A replace(A a) { // NB: not P
    return static_cast<A>(a);
  }
};
template<class P, class A>
struct replace_argument<P,
  A,
  decltype(void(task_param<P>::replace(std::declval<A>())))> {
  static constexpr bool special = true;
  static decltype(auto) replace(A a) {
    return task_param<P>::replace(static_cast<A>(a));
  }
};

template<class T>
struct must_bind : std::integral_constant<bool,
                     std::is_base_of_v<data::bind_tag, T> ||
                       std::is_base_of_v<data::send_tag, T>> {};
template<class T>
constexpr bool must_bind_v = must_bind<T>::value;

// For each parameter-type/argument pair we have either an Index (the size of
// a required index launch, or nothing for an empty vector), std::monostate
// (for a required single
// launch), or std::nullptr_t (don't care).
using Index = std::optional<Color>;

template<class P, class A, class = void>
struct launch {
  static auto get(const A &) {
    return nullptr;
  }
};
template<class P,
  class T,
  data::layout L,
  class Topo,
  typename Topo::index_space S>
struct launch<P, data::field_reference<T, L, Topo, S>> {
  static Index get(const data::field_reference<T, L, Topo, S> & r) {
    return r.topology().colors();
  }
};
template<class P,
  class T,
  data::layout L,
  class Topo,
  typename Topo::index_space S>
struct launch<P, data::multi_reference<T, L, Topo, S>> {
  static Index get(const data::multi_reference<T, L, Topo, S> & r) {
    return r.map().colors();
  }
};

template<class T>
struct launch_combine {
  launch_combine(const T & t) : t(t) {} // for CTAD

  static constexpr bool single = !std::is_same_v<T, Index>;

  // TIP: fold-expression allows different types at each level
  template<class U>
  auto & operator|(const launch_combine<U> & c) const {
    if constexpr(std::is_same_v<T, std::nullptr_t>)
      return c;
    else {
      if constexpr(!std::is_same_v<U, std::nullptr_t>) {
        static_assert(std::is_same_v<T, U>, "implied launch types conflict");
        if constexpr(!std::is_same_v<T, std::monostate>) {
          if(!t)
            return c;
          if(c.t && *t != *c.t)
            flog_fatal(
              "implied launch sizes " << *t << " and " << *c.t << " conflict");
        }
      }
      return *this;
    }
  }
  const T & value() const {
    return t;
  }
  auto get() const {
    if constexpr(!single)
      return t.value_or(0);
    else
      return std::monostate();
  }

private:
  T t;
};

template<class P, class A>
auto
launch_size_single(const A & a) {
  return launch<std::remove_cvref_t<P>, A>::get(a);
}

template<class... PP, class... AA>
auto
launch_size(std::tuple<PP...> *, const AA &... aa) {
  return (
    launch_combine(nullptr) | ... | launch_combine(launch_size_single<PP>(aa)));
}
template<class P, class... AA>
auto
launch_size(const AA &... aa) {
  return launch_size(static_cast<P *>(nullptr), aa...);
}

template<class F>
void ignore(F); // work around GCC bug #119343

// Verify that two task variants have almost-identical signatures:
template<class, class, class, class>
struct consistent_params;
template<class... TT1, class S1, class... TT2, class S2>
struct consistent_params<std::tuple<TT1...>, S1, std::tuple<TT2...>, S2>
  : std::bool_constant<(
      (std::is_same_v<TT1, TT2> ||
        (std::is_same_v<TT1, S1> && std::is_same_v<TT2, S2>)) &&
      ...)> {};
// Accept function_traits types as common "subexpressions":
template<class F1, class S1, class F2, class S2>
using consistent_signatures = std::conjunction<
  std::is_same<typename F1::return_type, typename F2::return_type>,
  consistent_params<typename F1::arguments_type,
    S1,
    typename F2::arguments_type,
    S2>>;
template<class V, class S1, class S2>
struct consistent_variants
  : consistent_signatures<util::function_t<V::template task<S1>>,
      S1,
      util::function_t<V::template task<S2>>,
      S2> {};
} // namespace detail

/// An MPI group of processes on which to execute a task.
/// Use for external resources that must be accessed per-process.
/// Declare a task parameter as a \c match or \c concurrent to select it.
/// \note In the current implementation, the only group available on backends
///   other than Legion is that of \c MPI_COMM_WORLD.
struct group : data::convert_tag {
  using ptr = std::shared_ptr<util::mpi::group>;
  /// A featureless task parameter for using a \c group.
  /// Each point task for a task using one runs on the process with the
  /// corresponding rank in the group (so such a launch must have a size no
  /// greater than that of the group).
  ///
  /// Other parameters to such a task may be merely movable and can be
  /// pointers to non-const types.  However, if they are references, the
  /// temporary objects to which they bind must be movable and must not
  /// themselves bind references to temporaries.
  struct match {};
  /// A featureless task parameter for using a \c group concurrently.
  /// Beyond the semantics for \c match, point tasks for a task using one run
  /// concurrently.
  /// \remark Collective operations can be used only if there are as many
  ///   point tasks as processes.
  struct concurrent : match {};

  /// Holds no group.
  /// Must not be used as a task argument.
  group() = default;

  /// Construct from an MPI group.
  /// Except with the Legion backend, it must be equivalent to that of
  /// `MPI_COMM_WORLD`.
  /// \param g ownership transferred to the `group`
  explicit group(MPI_Group g) : group(util::mpi::group(g)) {
    if(FLECSI_BACKEND != FLECSI_BACKEND_legion &&
       p->diff(util::mpi::group::world())) {
      flog_fatal("custom groups require use of the Legion backend");
    }
  }

  /// Access the owned MPI group.
  operator MPI_Group() const {
    return *p;
  }

#ifdef DOXYGEN
  /// Copyable.
  group(const group &);
#endif

  /// Construct with the group of \c MPI_COMM_WORLD.
  static group world() {
    return util::mpi::group::world();
  }

  const ptr & view() const {
    return p;
  }

private:
  group(util::mpi::group g)
    : p(std::make_shared<util::mpi::group>(std::move(g))) {}
  ptr p;
};
/// \}
} // namespace exec

/// An MPI communicator usable in a task.
/// Declare a task parameter as a \c ref to use it.
/// \note In the current implementation, the only communicators available on
///   backends other than Legion are those with the group of \c MPI_COMM_WORLD.
///
/// \ns.
/// \ingroup execution
struct comm : data::convert_tag {
  using ptr = std::shared_ptr<util::mpi::comm>;

  /// A task parameter for using a \c comm.
  /// Conveys the semantics for \c group::concurrent and \c point_mutex;
  /// furthermore, the number of point tasks is set to that of processes.
  /// \see exec::mapping
  struct ref : data::send_tag, exec::group::concurrent {
    ref(ptr p) : p(std::move(p)) {}

    /// Use in MPI calls.
    operator MPI_Comm() const {
      return *p;
    }

    template<class F>
    void send(F && f) {
      exec::point_mutex::lease lease;
      f(lease, &comm::mut);
      exec::group::concurrent con;
      std::forward<F>(f)(con, &comm::g);
    }

  private:
    ptr p;
  };

  /// Holds no communicator.
  /// Must not be used as a task argument.
  comm() = default;

  /// Creates a communicator from the passed group.
  explicit comm(const exec::group & grp)
    : p(std::make_shared<util::mpi::comm>(
        util::mpi::comm::create(MPI_COMM_WORLD, grp))),
      g(grp) {}

  /// Movable.
  comm(comm &&) = default;
  comm & operator=(comm &&) & = default;

  /// Return a new communicator with the group of \c MPI_COMM_WORLD.
  static comm world() {
    return comm(exec::group::world());
  }
  const exec::group::ptr & view() const {
    return g.view();
  }

  ref use() const {
    if(!p)
      flog_fatal("empty comm as task argument");
    return p;
  }

private:
  ptr p;
  exec::group g;
  exec::point_mutex mut;
};

namespace exec {
/// \addtogroup execution
/// \{

/// A function that assigns point tasks to processes.
/// Declare a task parameter as a \c point to use it.
/// \note In the current implementation, the only usable function is \c block.
struct mapping : data::convert_tag {
  struct point;

  /// Return an object that assigns contiguous sets of point tasks.
  /// The substrings are of equal size, with the lowest ranks assigned one
  /// extra as needed.
  /// \see \c data::launch::block
  static mapping block() {
    return {};
  }

private:
  mapping() = default;
};

// Replaces certain task arguments before conversion to the parameter type.
template<class P, class T>
decltype(auto)
replace_argument(T && t) {
  return detail::replace_argument<std::remove_cvref_t<P>, T &&>::replace(
    std::forward<T>(t));
}

namespace detail {
template<class P, template<class> class F>
constexpr bool has_param = F<P>::value;

template<class P, template<class> class F>
constexpr bool has_param<const P, F> = has_param<P, F>;
template<class P, template<class> class F>
constexpr bool has_param<volatile P, F> = has_param<P, F>;
template<class P, template<class> class F>
constexpr bool has_param<P &, F> = has_param<P, F>;
template<class P, template<class> class F>
constexpr bool has_param<P &&, F> = has_param<P, F>;

template<class... PP, template<class> class F>
constexpr bool has_param<std::tuple<PP...>, F> = (has_param<PP, F> || ...);
template<class P, template<class> class F>
constexpr bool has_param<std::optional<P>, F> = has_param<P, F>;
template<class... PP, template<class> class F>
constexpr bool has_param<std::variant<PP...>, F> = (has_param<PP, F> || ...);

template<class P, template<class> class F>
constexpr bool has_param<std::vector<P>, F> = has_param<P, F>;

template<std::derived_from<data::params_tag> P, template<class> class F>
constexpr bool has_param<P, F> =
  has_param<decltype(std::declval<P>().flecsi_params()), F>;

template<class T>
using is_group = std::is_base_of<group::match, T>;
// We offer concurrent forward progress only for rank-matched tasks because it
// would be difficult if not impossible to synchronize among point tasks
// running on unknown processes.
template<class T>
using is_concurrent = std::is_base_of<group::concurrent, T>;
template<class T>
using is_comm = std::is_same<T, comm::ref>;
template<class T>
using is_mapping = std::is_same<T, mapping::point>;

// Since our Legion task wrapper does not depend on argument types, even for
// an MPI task we must eagerly create parameters and objects for any
// references that require a conversion.  The following progression from task
// argument to task parameter results:
// 1. argument, with the reference introduced by any forwarding function
// 2. the result of replace_argument
// 3. the result of make_parameter (with convert applied for vectors)
// 4. mpi_params, or the result of bind_tuple
// 5. actual task parameter, without cv-qualification (with convert again)
// We derive #2 from #5 and #1.  For non-synchronous tasks, we derive #3 from
// #5 and #4 from #3.  For synchronous tasks, #4 is identical to #5;
// #3 is simply #2 or else the type of a
// "temporary" to which to bind a reference.
// That situation can arise for an element type of a optional, variant, tuple,
// or vector, in which case #3 is the same kind containing the result(s).

template<class P, class A>
struct replaced {
  using type = decltype(exec::replace_argument<P>(std::declval<A>()));
};

template<class To, class From> // from C++23
constexpr bool reference_converts_from_temporary_v =
  std::is_reference_v<To> && std::is_convertible_v<From, To> &&
  !(std::is_reference_v<From> &&
    // Take advantage of any (backported) tuple-initialization check:
    std::conditional_t<
      std::is_convertible_v<std::tuple<int>, std::tuple<const long &>>,
      std::is_convertible<std::add_pointer_t<From>, std::add_pointer_t<To>>,
      std::is_convertible<std::tuple<From>, std::tuple<To>>>::value);
template<class P, class A>
constexpr bool temporary_v =
  reference_converts_from_temporary_v<P, A> ||
  (((std::is_lvalue_reference_v<P> &&
      std::is_const_v<std::remove_reference_t<P>>) ||
     std::is_rvalue_reference_v<P>) &&
    !std::is_convertible_v<A, P>); // convert<> may be required

template<class R, class T>
using same_ref_t = std::conditional_t<std::is_lvalue_reference_v<R>, T &, T &&>;
template<class C, class T> // similar to std::forward_like
using element_t = same_ref_t<C,
  util::maybe_const<std::is_const_v<std::remove_reference_t<C>>, T>>;

template<class P, class A, class D = std::decay_t<A>>
struct sync_storage {
  static constexpr bool temporary =
    temporary_v<P, typename replaced<P, A>::type>;
  static_assert(
    !temporary || std::is_move_constructible_v<std::remove_reference_t<P>>,
    "references to non-movable types must bind directly");
  static_assert(!std::conditional_t<temporary, // avoid unneeded instantiation
                  sync_storage<std::remove_cvref_t<P>, A, D>,
                  sync_storage>::temporary,
    "synchronous tasks cannot accept references that require nested "
    "conversions");
  using type = typename std::
    conditional_t<temporary, std::remove_cvref<P>, replaced<P, A>>::type;
};
template<class P, class A>
using sync_storage_t = typename sync_storage<P, A>::type;
template<class... PP, class T, class... AA>
struct sync_storage<std::tuple<PP...>, T, std::tuple<AA...>> {
  static constexpr bool temporary =
    (sync_storage<PP, element_t<T, AA>>::temporary || ...);
  using type = typename std::conditional_t<temporary,
    std::type_identity<std::tuple<sync_storage_t<PP, element_t<T, AA>>...>>,
    replaced<std::tuple<PP...>, T>>::type; // instantiated only if needed
};
template<class... PP, class T, class... AA>
struct sync_storage<std::variant<PP...>, T, std::variant<AA...>> {
  static constexpr bool temporary =
    (sync_storage<PP, element_t<T, AA>>::temporary || ...);
  using type = typename std::conditional_t<temporary,
    std::type_identity<std::variant<sync_storage_t<PP, element_t<T, AA>>...>>,
    replaced<std::variant<PP...>, T>>::type; // instantiated only if needed
};
template<class P, class V, class A>
struct sync_storage<std::optional<P>, V, std::optional<A>> {
  static constexpr bool temporary = sync_storage<P, element_t<V, A>>::temporary;
  using type = typename std::conditional_t<temporary,
    std::type_identity<std::optional<sync_storage_t<P, element_t<V, A>>>>,
    replaced<std::optional<P>, V>>::type;
};
template<class P, std::size_t N, class V, class A>
struct sync_storage<std::array<P, N>, V, std::array<A, N>> {
  static constexpr bool temporary = sync_storage<P, element_t<V, A>>::temporary;
  using type = typename std::conditional_t<temporary,
    std::type_identity<std::array<sync_storage_t<P, element_t<V, A>>, N>>,
    replaced<std::array<P, N>, V>>::type;
};
template<class P, class V, class A>
struct sync_storage<std::vector<P>, V, std::vector<A>> {
  static constexpr bool temporary = sync_storage<P, element_t<V, A>>::temporary;
  using type = typename std::conditional_t<temporary,
    std::type_identity<std::vector<sync_storage_t<P, element_t<V, A>>>>,
    replaced<std::vector<P>, V>>::type;
};

template<class F, class A, std::size_t... II>
decltype(auto)
visit_index(F && f, A && v, std::index_sequence<II...>) {
  static constexpr std::array tab{+[](F && f, A && v) -> decltype(auto) {
    return f(util::constant<II>(), std::get<II>(std::forward<A>(v)));
  }...};
  return tab[v.index()](std::forward<F>(f), std::forward<A>(v));
}
template<class F, class A>
decltype(auto)
visit_index(F && f, A && v) {
  if(v.valueless_by_exception())
    throw std::bad_variant_access();
  return visit_index(std::forward<F>(f),
    std::forward<A>(v),
    std::make_index_sequence<
      std::variant_size_v<std::remove_reference_t<A>>>());
}

template<class>
struct is_tuple : std::false_type {};
template<class... TT>
struct is_tuple<std::tuple<TT...>> : std::true_type {};
template<class>
struct is_variant : std::false_type {};
template<class... TT>
struct is_variant<std::variant<TT...>> : std::true_type {};
template<class>
struct is_optional : std::false_type {};
template<class T>
struct is_optional<std::optional<T>> : std::true_type {};
template<class>
struct is_array : std::false_type {};
template<class T, std::size_t N>
struct is_array<std::array<T, N>> : std::true_type {};
template<class>
struct is_vector : std::false_type {};
template<class T>
struct is_vector<std::vector<T>> : std::true_type {};

template<class T, class U>
T convert(U && u);
template<class... TT, class... UU>
std::tuple<TT...>
convert_tuple(std::tuple<TT...> *, UU &&... uu) {
  return {convert<TT>(std::forward<UU>(uu))...};
}

template<class T, class U>
T
convert(U && u) { // deep implicit conversions
  using D = std::remove_cvref_t<U>; // NB: T is untransformed
  if constexpr(is_tuple<T>::value && is_tuple<D>::value)
    return apply(
      [](auto &&... xx) {
        return convert_tuple(
          static_cast<T *>(nullptr), std::forward<decltype(xx)>(xx)...);
      },
      std::forward<U>(u));
  else if constexpr(is_variant<T>::value && is_variant<D>::value)
    return visit_index(
      [](auto i, auto && x) {
        return T(std::in_place_index<i.value>,
          convert<std::variant_alternative_t<i.value, T>>(
            std::forward<decltype(x)>(x)));
      },
      std::forward<U>(u));
  else if constexpr(is_optional<T>::value && is_optional<D>::value)
    return u ? T(convert<typename T::value_type>(*std::forward<decltype(u)>(u)))
             : std::nullopt;
  else if constexpr(is_vector<T>::value && is_vector<D>::value &&
                    !std::is_convertible_v<U &&, T>) {
    const auto t = std::views::transform(u, [](auto && x) { // && for bool
      return convert<typename T::value_type>(
        static_cast<same_ref_t<U &&, std::remove_reference_t<decltype(x)>>>(x));
    });
    return {t.begin(), t.end()};
  }
  else if constexpr(is_array<T>::value && is_array<U>::value) {
    return std::apply(
      [](auto &&... args) {
        return T{convert<typename T::value_type>(
          std::forward<decltype(args)>(args))...};
      },
      std::forward<U>(u));
  }
  else
    return std::forward<U>(u);
}

template<class... FF>
auto
make_tuple(FF... ff) { // use -> decltype(auto)
  return std::tuple<decltype(std::move(ff)())...>(std::move(ff)()...);
}

template<bool S, class P>
struct param_helper {
  static_assert(S || std::is_move_constructible_v<P>,
    "only synchronous tasks can accept (references to) non-movable types");
  // This is not used when S, but the assertions are:
  using type = P;
};
template<bool M, bool S>
struct protocol {
  template<class P>
  struct param_storage : param_helper<S, P> {};
  template<class P>
  using param_storage_t = typename param_storage<P>::type;
  template<class P>
  struct param_storage<const P> : param_storage<P> {};
  template<class P>
  struct param_storage<P &> : param_storage<P> {
    static_assert((M && S) || std::is_const_v<P>,
      "only synchronous per-process tasks can accept non-const references");
  };
  template<class P>
  struct param_storage<P &&> : param_storage<P> {
    static_assert(M && S,
      "only synchronous per-process tasks can accept rvalue references");
  };
  template<class P>
  struct param_storage<P *> : param_helper<S, P *> {
    static_assert(M || std::is_const_v<P> || std::is_function_v<P>,
      "only per-process tasks can accept non-const pointers");
  };
  template<data::layout L, class T, Privileges P>
  struct param_storage<data::accessor<L, T, P>>
    : param_helper<S, data::accessor<L, T, P>> {
    static_assert(
      data::portable_v<T> ||
        (M && (privilege_count(P) <= 1 ||
                !privilege_read(get_privilege(privilege_count(P) - 1, P)))),
      "only per-process tasks can accept non-portable field accessors; "
      "they must not access ghosts");
  };
  // NB: this recursion happens regardless of must_convert.
  template<class... PP>
  struct param_storage<std::tuple<PP...>> {
    using type = std::tuple<param_storage_t<PP>...>;
  };
  template<class... PP>
  struct param_storage<std::variant<PP...>> {
    using type = std::variant<param_storage_t<PP>...>;
  };
  template<class P>
  struct param_storage<std::optional<P>> {
    using type = std::optional<param_storage_t<P>>;
  };
  template<class P, std::size_t N>
  struct param_storage<std::array<P, N>> {
    using type = std::array<param_storage_t<P>, N>;
  };
  template<class P>
  struct param_storage<std::vector<P>> {
    using type = std::vector<param_storage_t<P>>;
  };

  template<class, class...>
  struct params_helper;
  template<class P, class... PP>
  struct params_helper<P, std::tuple<PP &...>>
    : std::conditional_t<true,
        param_helper<S, P>, // we can't choose a different storage type
        std::void_t<param_storage_t<const PP &>...>> {};
  template<class P>
    requires std::is_base_of_v<data::params_tag, P>
  struct param_storage<P>
    : params_helper<P, decltype(std::declval<P>().flecsi_params())> {};

  template<class P, bool C = false, class A>
  static decltype(auto) make_parameter(A && a) {
    if constexpr(!M || C)
      static_assert(std::is_copy_constructible_v<P>,
        "only per-process tasks can accept non-copyable parameters by value");
    return convert<typename std::conditional_t<S,
      sync_storage<P, A &&>,
      std::type_identity<param_storage_t<P>>>::type // always instantiated
      >(exec::replace_argument<P>(std::forward<A>(a)));
  }

  template<bool C, class... PP, class... AA>
  static auto make_parameters(std::tuple<PP...> * /* to deduce PP */,
    AA &&... aa) {
    return make_tuple([&]() -> decltype(auto) {
      return make_parameter<PP, C>(std::forward<AA>(aa));
    }...);
  }
};

template<class... PP, class B>
auto
convert_parameters(std::tuple<PP...> *, B && bound) {
  return std::apply(
    [&bound](auto &&... bb) { // just to get adjusted element types
      return convert<
        std::tuple<std::conditional_t<std::is_convertible_v<decltype(bb), PP>,
          decltype(bb),
          std::remove_cvref_t<PP>>...>>(std::forward<B>(bound));
    },
    std::forward<B>(bound));
}
} // namespace detail

template<auto & F, TaskAttributes A>
struct launch {
  using function = util::function_t<F>;
  using Params = typename function::arguments_type;
  using Return = std::remove_cv_t<typename function::return_type>;
  static constexpr auto proc = mask_to_processor_type(A);
  // When we have custom groups/mappings, we will have to trap the nomination
  // of two that differ, but for now it's just that 0 or 1 might be.
  static constexpr bool mpi = proc == processor::mpi,
                        matched =
                          mpi || detail::has_param<Params, detail::is_group>,
                        concurrent =
                          detail::has_param<Params, detail::is_concurrent>,
                        comm =
                          mpi || detail::has_param<Params, detail::is_comm>,
                        mapped = detail::has_param<Params, detail::is_mapping>,
                        sync = mpi || A & synchronous_impl;
  static_assert(!mapped || (matched && !mpi),
    "tasks can be mapped only to specified processes");
  using protocol = detail::protocol<matched, sync>;

  template<class... AA>
  static auto params(AA &&... aa) {
    return protocol::template make_parameters<mapped>(
      static_cast<Params *>(nullptr), std::forward<AA>(aa)...);
  }

  // Returns the prolog and the number of point tasks for the given arguments
  // (or std::monostate() if a single launch is appropriate).
  template<class P, class... AA>
  static auto prepare(P &, AA &&...);

  template<class P>
  static auto call(P && params) noexcept {
    return util::annotation::rguard<util::annotation::execute_task_user>(
             util::symbol<F>()),
           apply(F,
             detail::convert_parameters(
               static_cast<Params *>(nullptr), std::forward<P>(params)));
  }
};

/// An explicit launch domain size.
struct launch_domain {
  /// The number of point tasks to execute.
  Color size_;
};

struct cpu;
struct gpu;
struct omp;

namespace detail {
template<class>
struct kokkos_space; // undefined
template<class S>
using kokkos_space_t = typename kokkos_space<S>::type;
template<>
struct kokkos_space<cpu> {
#ifdef KOKKOS_ENABLE_SERIAL
  using type = Kokkos::Serial;
#endif
};
template<>
struct kokkos_space<gpu> {
#ifdef KOKKOS_ENABLE_CUDA
  using type = Kokkos::Cuda;
#elif defined(KOKKOS_ENABLE_HIP)
  using type = Kokkos::HIP;
#endif // otherwise undefined
};
template<>
struct kokkos_space<omp> {
#ifdef KOKKOS_ENABLE_OPENMP
  using type = Kokkos::OpenMP;
#endif // otherwise undefined
};

template<class, class = void>
struct has_space : std::false_type {};
template<class S>
struct has_space<S, std::void_t<kokkos_space_t<S>>> : std::true_type {};

template<class S, bool = has_space<S>::value>
struct kokkos_base {};
template<class S>
struct kokkos_base<S, true> {
  kokkos_space_t<S> kok;
};
} // namespace detail

/// Executor derivation.
template<class S, class D>
struct executor_base : private detail::kokkos_base<S> {
  executor_base(detail::kokkos_space_t<S> k)
    : executor_base::kokkos_base{std::move(k)} {}

  /// \see \c executor
  template<class C, class F>
  void for_each(C && c, F && f) const {
    d().named({}).for_each(std::forward<C>(c), std::forward<F>(f));
  }
  /// \see \c executor
  template<class R, class T, class C, class F>
  [[nodiscard]] T reduce(C && c, F && f) const {
    return d().named({}).template reduce<R, T>(
      std::forward<C>(c), std::forward<F>(f));
  }

  /// Read a value stored in this executor's memory space.
  /// \param p \c single accessor, for instance
  template<std::indirectly_readable P>
  auto copy(const P & p) const {
    using R = std::iter_value_t<P>;
    R ret;
    Kokkos::deep_copy(this->kok,
      Kokkos::View<R *, Kokkos::HostSpace>{&ret, 1},
      Kokkos::View<const R *, typename decltype(this->kok)::memory_space>(
        std::to_address(p), 1));
    this->kok.fence();
    return ret;
  }

  /// Return the Kokkos execution space in use.
  auto kokkos() const {
    return this->kok;
  }

private:
  struct no_label {};

  template<class C>
  struct forall_t {
    template<class F>
    void operator->*(F f) && {
      e.for_each(std::move(c), std::move(f));
    }
    const D & e;
    C c;
  };
  template<class C, class R, class T>
  struct reduceall_t {
    template<class F>
    [[nodiscard]] T operator->*(F f) && {
      return e.template reduce<R, T>(std::move(c), std::move(f));
    }
    const D & e;
    C c;
  };

  const D & d() const {
    return static_cast<const D &>(*this);
  }

public:
  template<class P>
  forall_t<P> flecsi_macro_forall(P && p) const {
    return {d(), std::forward<P>(p)};
  }
  template<class R, class T, class P>
  reduceall_t<P, R, T>
  flecsi_macro_reduceall(R *, T *, P && p, no_label) const {
    return {d(), std::forward<P>(p)};
  }
};

// Users need not be aware of these as different classes: they just call any
// subsequence of {threads, named} to get an object that can launch a kernel.
// In fact, each produces a class earlier in the following sequence.

/// Parallel operations given a name for debugging or profiling.
template<class S, unsigned T, unsigned B>
struct executor : executor_base<S, executor<S, T, B>> {
  explicit executor(detail::kokkos_space_t<S> k, std::string n)
    : executor::executor_base(std::move(k)), name(std::move(n)) {}

private:
  // auto to avoid requiring Kokkos for merely choosing the execution space.
  auto range(util::id n) const {
    auto k = this->kokkos();
    return exec::policy_type<decltype(k), Kokkos::LaunchBounds<T, B>>(k, 0, n);
  }

public:
  /// Apply a function to every element of a range.
  /// \param c sized random-access range, potentially copied
  template<class C, class F>
  void for_each(C && c, F && f) const {
    kok::parallel_for(
      name, range(c.size()), std::forward<C>(c), std::forward<F>(f));
  }
  /// Reduce the results of a function applied to every element of a range.
  /// \tparam R reduction operation type
  /// \tparam A accumulator type
  template<class R, class A, class C, class F>
  [[nodiscard]] A reduce(C && c, F && f) const {
    return kok::parallel_reduce<R, A>(
      name, range(c.size()), std::forward<C>(c), std::forward<F>(f));
  }

private:
  std::string name;
};
/// Parallel operations with thread configuration.
template<class S, unsigned T, unsigned B>
struct blocks : executor_base<S, blocks<S, T, B>> {
  /// Specify a name for an operation.
  /// \return \c executor
  auto named(std::string n) const {
    return executor<S, T, B>(this->kokkos(), std::move(n));
  }
};
/// A node-local context for potentially parallel operations.
template<class S>
struct agent : executor_base<S, agent<S>> {
  /// Specify threads and blocks for an operation.
  /// These are ignored if not supported by the execution space.
  /// \see \c Kokkos::LaunchBounds
  /// \return \c blocks
  template<unsigned T, unsigned B>
  auto threads() const {
    return blocks<S, T, B>{{this->kokkos()}};
  }
  /// \see \c blocks
  auto named(std::string n) const {
    return threads<0, 0>().named(std::move(n));
  }
};

struct space_base;
template<class T>
concept space_parameter = std::derived_from<T, space_base>;

/// An execution space.
/// A task is executed in the space it declares as a parameter.
/// Pass \c exec::on as the corresponding argument.
struct space_base : data::bind_tag, data::convert_tag {
  /// Information about a task launch.
  struct tasks {
    Color size, ///< Number of task instances.
      index; ///< Current task instance (or point task) number.

    static tasks make(Color n, Color i) { // for implicit conversions
      return {n, i};
    }
  };
  /// Describe the tasks launched.
  const tasks & launch() const {
    return t;
  }

  tasks & bind() {
    return t;
  }

  template<class T>
  using keep = std::conditional_t<std::is_base_of_v<space_base, T>, T, void>;

private:
  tasks t{};
};
/// Execution space operations.
template<class S>
struct space : space_base, private detail::kokkos_base<S> {
  // Since derived executors should be able to outlive their bases, it makes
  // sense to allow a base executor to outlive its (potentially copied) space.

  /// Get an executor for potentially parallel operations on this space.
  agent<S> executor() const {
    return {{this->kok}};
  }
};

/// Single-core execution space.
struct cpu : space<cpu> {
  static constexpr processor proc = processor::loc;
};
/// GPU execution space.
/// \warning MPI backend: Running one process per node likely
///          leads to poor performance.
struct gpu : space<gpu> {
  static constexpr processor proc = processor::toc;
};
/// OpenMP execution space.
/// \warning MPI backend: Running one process per core likely
///          leads to poor performance.
struct omp : space<omp> {
  static constexpr processor proc = processor::omp;
};

template<processor>
struct processor_space;
template<>
struct processor_space<processor::loc> {
  using type = cpu;
};
template<>
struct processor_space<processor::toc> {
  using type = gpu;
};
template<>
struct processor_space<processor::omp> {
  using type = omp;
};
template<>
struct processor_space<processor::mpi> : processor_space<processor::loc> {};
template<processor P>
using processor_space_t = typename processor_space<P>::type;

/// The available accelerated execution space.  Defined as \c gpu or \c omp if
/// support for one of those is available, otherwise \c cpu.
using accelerator = std::conditional_t<detail::has_space<gpu>::value,
  gpu,
  std::conditional_t<detail::has_space<omp>::value, omp, cpu>>;

// Find the (single) execution space among parameter types (or void):
template<class T>
struct processor_combine {
  using type = T;
  template<class U>
  auto operator|(const processor_combine<U> c) const { // not actually called
    if constexpr(std::is_void_v<T>)
      return c;
    else {
      static_assert(std::is_void_v<U> || std::is_same_v<T, U>,
        "execution space types conflict");
      return *this;
    }
  }
};
template<class>
struct param_space;
template<class... TT>
struct param_space<std::tuple<TT...>> {
  using type = typename decltype((
    processor_combine<void>() | ... |
    processor_combine<space_base::keep<std::remove_cvref_t<TT>>>()))::type;
};

template<class, class, class = void>
struct has_variant : std::false_type {};
template<class V, class S>
struct has_variant<V, S, decltype(detail::ignore(V::template task<S>))>
  : std::true_type {};
template<class V>
struct has_variant<V, void, decltype(detail::ignore(V::task))>
  : std::true_type {};
template<class V, class S>
constexpr bool has_variant_v = has_variant<V, S>::value;
template<class V, class S>
constexpr bool use_variant_v =
  std::conjunction_v<detail::has_space<S>, has_variant<V, S>>;

// Dynamic selection will be a compatible extension.
template<class V>
using task_variant = std::conditional_t<use_variant_v<V, gpu>,
  gpu,
  std::conditional_t<use_variant_v<V, omp>, omp, cpu>>;

template<class V, class... SS>
constexpr bool consistent_task =
  (std::disjunction_v<std::negation<has_variant<V, SS>>,
     detail::consistent_variants<V, task_variant<V>, SS>> &&
    ...);

struct on_t : data::convert_tag {};
/// Placeholder argument that corresponds to an execution-\ref space task
/// parameter.
inline constexpr on_t on;

/// Identifies the point tasks on one process.
/// A task using one must also use a \c group or \c comm to establish the
/// meaning of ranks chosen; it may nonetheless have any number of point tasks
/// (so task parameters must be copyable).
/// \warning If there is more than one point task on a process, their mutable
///   pointer and reference parameters alias and their MPI communicators are
///   shared.
/// \remark A task with only a \c comm::ref and \c point as parameters will
///   have zero point tasks for want of constraints.
struct mapping::point : data::send_tag, data::bind_tag {
  /// Information about the point tasks on this process.
  const space_base::tasks & local() const {
    return loc;
  }

  template<class F>
  void send(F && f) {
    space_base::tasks t{};
    f(t, [](const mapping &) { return nullptr; });
    if(t.size) {
      const util::equal_map m(t.size, run::context::instance().processes());
      const auto [us, i] = m.invert(t.index);
      loc = loc.make(m[us].size(), i);
    }
  }

private:
  space_base::tasks loc;
};

template<class V>
constexpr bool synchronous_task = std::is_base_of_v<synchronous, V>;

/// \cond core
/// A simple version of \c std::bind_front.
/// \endcond
template<auto & F, class... AA>
struct partial : std::tuple<AA...> {
  using Base = typename partial::tuple;
  using Base::Base;
  // Clang 8.0.1--10.0 considers the inherited tuple::tuple() non-constexpr:
  constexpr partial() = default;
  constexpr partial(const Base & b) : Base(b) {}
  constexpr partial(Base && b) : Base(std::move(b)) {}

  template<class... TT>
  constexpr decltype(auto) operator()(TT &&... tt) const & {
    return std::apply(F,
      // we have to call static_cast over *this due to the bug in cuda10+gcc9.0
      // configuration
      std::tuple_cat(
        std::tuple<const AA &...>(static_cast<const Base &>(*this)),
        std::forward_as_tuple(std::forward<TT>(tt)...)));
  }
  template<class... TT>
  constexpr decltype(auto) operator()(TT &&... tt) && {
    return std::apply(F,
      std::tuple_cat(std::tuple<AA &&...>(static_cast<Base &&>(*this)),
        std::forward_as_tuple(std::forward<TT>(tt)...)));
  }

  static partial param; // not defined; use as "f<decltype(p.param)>"
};
/// \}
} // namespace exec

/// \addtogroup execution
/// \{

/// Partially apply a function.
/// \tparam F function to call
/// \tparam AA leading arguments
/// \return a function object
/// \note A task that accepts the result will usually be a function template:
///   \code
///   void func(/*...*/);
///   template<class F>
///   void task(F f) {f(/* ... */);}
///   void client(scheduler &s) {
///     auto p = make_partial<func>(/*...*/);
///     s.execute<task<decltype(p)>>(p);  // note explicit template argument
///   }
///   \endcode
///
/// \ns.
/// \deprecated Use a lambda or \c std::bind_front.
template<auto & F, class... AA>
[[deprecated("use lambda or std::bind_front")]] constexpr exec::partial<F,
  std::decay_t<AA>...>
make_partial(AA &&... aa) {
  return {std::forward<AA>(aa)...};
}

namespace exec::detail {
template<class P, class A>
struct replace_argument<P,
  A,
  std::enable_if_t<
    std::is_base_of_v<data::arg_tag, std::remove_reference_t<A>>>> {
  static constexpr bool special = true;
  static decltype(auto) replace(A a) {
    return exec::replace_argument<P>(static_cast<A>(a).flecsi_arg());
  }
};

template<>
struct task_param<cpu> {
  static cpu replace(const on_t &) {
    return {};
  }
};
template<>
struct task_param<gpu> {
  static gpu replace(const on_t &) {
    return {};
  }
};
template<>
struct task_param<omp> {
  static omp replace(const on_t &) {
    return {};
  }
};

template<class R>
struct task_param<future<R>> {
  template<launch_type_t type>
  static future<R> replace(const future<R, type> &) {
    return {};
  }
};

template<class R, launch_type_t type>
struct must_convert<future<R, type>> : std::true_type {};
template<class R>
struct must_bind<future<R>> : std::true_type {};

template<class P, class T>
struct launch<P, future<T, launch_type_t::index>> {
  static Index get(const future<T, launch_type_t::index> & f) {
    return f.size();
  }
};

template<>
struct task_param<point_mutex::lease> {
  static point_mutex::lease replace(point_mutex &) {
    return {};
  }
  // point_mutex&& would be a waste (at least of a std::move).
};
template<>
struct launch<point_mutex::lease, point_mutex> {
  static Index get(const point_mutex & m) {
    return m.size();
  }
};

template<>
struct task_param<group::match> {
  static group::match replace(const group &) {
    return {};
  }
};
template<>
struct task_param<group::concurrent> {
  static group::concurrent replace(const group &) {
    return {};
  }
};

template<>
struct task_param<comm::ref> {
  static comm::ref replace(comm & c) {
    return c.use();
  }
  static comm::ref replace(comm && c) {
    return c.use();
  }
};
template<>
struct launch<comm::ref, comm> {
  static Index get(const comm &) {
    return {};
  }
};

template<>
struct task_param<mapping::point> {
  static mapping::point replace(const mapping &) {
    return {};
  }
};

template<class P, std::size_t N>
struct task_param<std::array<P, N>> {
  // Copy (breaking non-const reference parameters) only if necessary:
  template<class A>
    requires(N != 0 && replace_argument<P, const A &>::special)
  static auto replace(const std::array<A, N> & arr) {
    return make(arr, std::make_index_sequence<N>{});
  }

  template<class A>
    requires(N != 0 && replace_argument<P, A &&>::special)
  static auto replace(std::array<A, N> && arr) {
    return make(std::move(arr), std::make_index_sequence<N>{});
  }

private:
  template<class T, std::size_t... Is>
  static auto make(T && arr, std::index_sequence<Is...>) {
    static constexpr auto fwd = []<class E>(E & x) {
      return static_cast<detail::same_ref_t<T, E>>(x);
    };
    return std::array{exec::replace_argument<P>(fwd(arr[Is]))...};
  }
};
template<class T, std::size_t N>
struct must_convert<std::array<T, N>>
  : std::conditional_t<N != 0, must_convert<T>, std::false_type> {};
template<class P, std::size_t N, class A>
struct launch<std::array<P, N>, std::array<A, N>> {
  static auto get(const std::array<A, N> & arr) {
    return apply(
      [](auto &&... aa) {
        return (
          launch_combine(nullptr) | ... | launch_combine(launch<P, A>::get(aa)))
          .value();
      },
      arr);
  }
};

template<class T, std::size_t N>
struct must_bind<std::array<T, N>>
  : std::conditional_t<N != 0, must_bind<T>, std::false_type> {};

template<class P>
struct task_param<std::vector<P>> {
  // Copy (breaking non-const reference parameters) only if necessary:
  template<class A,
    class = std::enable_if_t<replace_argument<P, const A &>::special>>
  static auto replace(const std::vector<A> & v) {
    return make(v);
  }
  template<class A,
    class = std::enable_if_t<replace_argument<P, A &&>::special>>
  static auto replace(std::vector<A> && v) {
    return make(std::move(v));
  }

private:
  template<class T>
  static auto make(T && v) {
    const auto t = std::views::transform(v, [](auto && x) -> decltype(auto) {
      return exec::replace_argument<P>(static_cast<
        detail::same_ref_t<T &&, std::remove_reference_t<decltype(x)>>>(x));
    });
    return std::vector(t.begin(), t.end());
  }
};
template<class T>
struct must_convert<std::vector<T>> : must_convert<T> {};
template<class P, class A>
struct launch<std::vector<P>, std::vector<A>> {
  using type = decltype(launch<P, A>::get(std::declval<A>()));
  static type get(const std::vector<A> & v) {
    launch_combine ret{type()};
    if constexpr(!std::is_same_v<A, bool>)
      for(auto & a : v)
        ret = ret | launch_combine(launch<P, A>::get(a));
    return ret.value();
  }
};
template<class T>
struct must_bind<std::vector<T>> : must_bind<T> {};

template<class... PP>
struct task_param<std::tuple<PP...>> {
  template<class... AA,
    class = std::enable_if_t<(
      replace_argument<std::remove_cvref_t<PP>, const AA &>::special || ...)>>
  static auto replace(const std::tuple<AA...> & t) {
    return make(t);
  }
  template<class... AA,
    class = std::enable_if_t<(
      replace_argument<std::remove_cvref_t<PP>, AA &&>::special || ...)>>
  static auto replace(std::tuple<AA...> && t) {
    return make(std::move(t));
  }

private:
  template<class T>
  static auto make(T && t) {
    return std::apply(
      [](auto &&... xx) {
        return make_tuple([&]() -> decltype(auto) {
          return exec::replace_argument<PP>(std::forward<decltype(xx)>(xx));
        }...);
      },
      std::forward<T>(t));
  }
};
template<class... TT>
struct must_convert<std::tuple<TT...>>
  : std::disjunction<must_convert<std::remove_cvref_t<TT>>...> {};
template<class... PP, class... AA>
struct launch<std::tuple<PP...>, std::tuple<AA...>> {
  static auto get(const std::tuple<AA...> & t) {
    return std::apply(
      [](auto &... xx) { return launch_size<std::tuple<PP...>>(xx...); }, t)
      .value();
  }
};
template<class... TT>
struct must_bind<std::tuple<TT...>> : std::disjunction<must_bind<TT>...> {};

template<class... PP>
struct task_param<std::variant<PP...>> {
  template<class... AA,
    class = std::enable_if_t<(
      replace_argument<std::remove_cvref_t<PP>, const AA &>::special || ...)>>
  static auto replace(const std::variant<AA...> & v) {
    return make(v);
  }
  template<class... AA,
    class = std::enable_if_t<(
      replace_argument<std::remove_cvref_t<PP>, AA &&>::special || ...)>>
  static auto replace(std::variant<AA...> && v) {
    return make(std::move(v));
  }

private:
  template<std::size_t I, class T>
  static decltype(auto) make1(T && x) {
    return exec::replace_argument<
      std::variant_alternative_t<I, std::variant<PP...>>>(std::forward<T>(x));
  }
  template<class V, std::size_t... II>
  static auto storage(V && v, std::index_sequence<II...>) -> std::variant<
    std::decay_t<decltype(make1<II>(std::get<II>(std::forward<V>(v))))>...>;

  template<class V>
  static auto make(V && v) {
    return visit_index(
      [](auto i, auto && x) {
        return decltype(storage(std::forward<V>(v),
          std::index_sequence_for<PP...>()))(std::in_place_index<i.value>,
          make1<i.value>(std::forward<decltype(x)>(x)));
      },
      std::forward<V>(v));
  }
};
template<class... TT>
struct must_convert<std::variant<TT...>>
  : std::disjunction<must_convert<TT>...> {};
template<class... PP, class... AA>
struct launch<std::variant<PP...>, std::variant<AA...>> {
  static auto get(const std::variant<AA...> & v) {
    return visit_index(
      [](auto i, auto & x) {
        return (
          launch_combine(std::decay_t<decltype(launch_size<std::tuple<PP...>>(
              std::declval<AA>()...)
                .value())>()) |
          launch_combine(launch_size_single<
            std::variant_alternative_t<i.value, std::variant<PP...>>>(x)))
          .value();
      },
      v);
  }
};
template<class... TT>
struct must_bind<std::variant<TT...>> : std::disjunction<must_bind<TT>...> {};

template<class P>
struct task_param<std::optional<P>> {
  template<class A,
    class = std::enable_if_t<
      replace_argument<std::remove_cvref_t<P>, const A &>::special>>
  static auto replace(const std::optional<A> & o) {
    return make(o);
  }
  template<class A,
    class =
      std::enable_if_t<replace_argument<std::remove_cvref_t<P>, A &&>::special>>
  static auto replace(std::optional<A> && o) {
    return make(std::move(o));
  }

private:
  template<class O>
  static auto make(O && o) {
    return o ? std::make_optional(
                 exec::replace_argument<P>(*std::forward<O>(o)))
             : std::nullopt;
  }
};
template<class T>
struct must_convert<std::optional<T>> : must_convert<T> {};
template<class P, class A>
struct launch<std::optional<P>, std::optional<A>> {
  using type = decltype(launch<P, A>::get(std::declval<A>()));
  static type get(const std::optional<A> & o) {
    return o ? launch<P, A>::get(*o) : type();
  }
};
template<class T>
struct must_bind<std::optional<T>> : must_bind<T> {};

template<class P>
struct task_param<P, std::enable_if_t<std::is_base_of_v<data::params_tag, P>>> {
  template<class A>
  static std::enable_if_t< // process arg_tag first if both are in use
    !std::is_base_of_v<data::arg_tag, std::remove_reference_t<A>>,
    P>
  replace(A && t) {
    // The template argument is a tuple of references that are stripped later.
    return std::make_from_tuple<P>(
      exec::replace_argument<decltype(std::declval<P &>().flecsi_params())>(
        std::forward<A>(t)));
  }
};
template<class P, class... AA>
struct launch<P,
  std::tuple<AA...>,
  std::enable_if_t<std::is_base_of_v<data::params_tag, P>>> {
  static auto get(const std::tuple<AA...> & t) {
    return launch<decltype(std::declval<P &>().flecsi_params()),
      std::tuple<AA...>>::get(t);
  }
};

template<class P, class A>
struct launch<P, A, std::enable_if_t<std::is_base_of_v<data::arg_tag, A>>> {
  static auto get(const A & a) {
    return launch_size_single<P>(a.flecsi_arg());
  }
};

template<class P>
struct launch<P, launch_domain> {
  static Index get(const launch_domain & d) {
    return d.size_;
  }
};
} // namespace exec::detail

///\}
} // namespace flecsi

#endif
