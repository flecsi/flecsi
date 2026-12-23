// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_UTIL_MPI_HH
#define FLECSI_UTIL_MPI_HH

#include "flecsi/config.hh"
#include "flecsi/util/array_ref.hh"
#include "flecsi/util/serialize.hh"

#include <algorithm>
#include <complex>
#include <cstddef> // byte
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stack>
#include <type_traits>

#include <mpi.h>

namespace flecsi {
namespace util {
namespace mpi {
/// \defgroup mpi-utils MPI
/// These require \c comm objects, not the MPI backend.
/// \ns{util::mpi}.
/// \ingroup utils
/// \{

#if MPI_VERSION < 4
typedef int offset_t, count_t;
#define FLECSI_MPI_C(f) f
#else
using count_t = MPI_Count;
using offset_t = MPI_Aint;
#define FLECSI_MPI_C(f) f##_c
#endif

inline void
test(int err) {
  if(err != MPI_SUCCESS) {
    char msg[MPI_MAX_ERROR_STRING + 1];
    int len;
    if(MPI_Error_string(err, msg, &len) != MPI_SUCCESS)
      len = 0;
    msg[len] = 0;
    flog_fatal("MPI error " << err << ": " << msg);
  }
}

namespace detail {
inline void
e2big(std::size_t a, std::size_t b = 0) {
  static constexpr auto cmax = std::numeric_limits<count_t>::max();
  if(MPI_VERSION < 4 && (a > cmax || b > cmax - a))
    flog_fatal("MPI message overflow! Try using an MPI-4 implementation for "
               "large count support!");
}

struct vector { // for *v functions
  explicit vector(count_t n) {
    off.reserve(n);
    sz.reserve(n);
  }

  std::vector<std::byte> data;
  std::vector<offset_t> off;
  std::vector<count_t> sz;

  void skip() {
    sz.push_back(0);
    off.push_back(data.size());
  }
  template<class T>
  void put(const T & t) {
    const auto n = data.size();
    const auto s = serial::size(t);
    e2big(n, s);
    off.emplace_back(n);
    sz.emplace_back(s);
    data.resize(n + s);
    auto * p = data.data() + n;
    serial::emit{p}(t);
  }
};

// Since keyvals are just ints and some MPI implementations use int for all
// handles, use the destructor as the tag:
template<auto &>
struct traits; // undefined
template<>
struct traits<MPI_Comm_free> {
  static inline const MPI_Comm null = MPI_COMM_NULL;
};
template<>
struct traits<MPI_Comm_free_keyval> {
  static inline const int null = MPI_KEYVAL_INVALID;
};
template<>
struct traits<MPI_Type_free> {
  static inline const MPI_Datatype null = MPI_DATATYPE_NULL;
};
template<>
struct traits<MPI_Op_free> {
  static inline const MPI_Op null = MPI_OP_NULL;
};
template<>
struct traits<MPI_Group_free> {
  static inline const MPI_Group null = MPI_GROUP_NULL;
};

template<auto & F>
struct unique {
protected:
  static constexpr auto & null = detail::traits<F>::null;
  using type = std::remove_cvref_t<decltype(null)>;

  unique() = default;
  unique(unique && u) noexcept {
    std::swap(h, u.h);
  }
  ~unique() {
    if(*this)
      test(F(&h));
  }

  unique & operator=(unique && u) & noexcept {
    unique sink(std::move(u));
    std::swap(h, sink.h);
    return *this;
  }

  type * out() noexcept {
    return &h;
  }

public:
  explicit operator bool() const noexcept {
    return h != null;
  }
  operator type() const noexcept {
    return h;
  }

private:
  type h = null;
};
} // namespace detail

struct keyval : detail::unique<MPI_Comm_free_keyval> {
  keyval() = default;
  explicit keyval(MPI_Comm_copy_attr_function * cp = MPI_COMM_NULL_COPY_FN,
    MPI_Comm_delete_attr_function * rm = MPI_COMM_NULL_DELETE_FN,
    void * s = nullptr) {
    test(MPI_Comm_create_keyval(cp, rm, out(), s));
  }
};

struct init {
  init(int argc, char ** argv) {
#if defined(GASNET_CONDUIT_IBV) || defined(GASNET_CONDUIT_UCX)
    // work around GASNet issues during application cleanup:
    // See line 149 of mpi_interop.cc as of Legion version 23.06.0
    setenv("GASNET_CATCH_EXIT", "0", 0);
#endif

    // The MPI backend always requires this, as does the Legion backend with
    // the MPI GASNet conduit, and it's become very common, so just use it:
    int provided;
    test(MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided));
    if(provided < MPI_THREAD_MULTIPLE)
      flog_fatal("MPI_THREAD_MULTIPLE unavailable");
    if(argc > 1)
      flog_fatal("unrecognized MPI option: " << argv[1]);
  }
  init(init &&) = delete;
  ~init() {
    if(finalize)
      test(MPI_Finalize());
  }
  static inline bool finalize = true; // for GASNet compatibility
};

struct group : detail::unique<MPI_Group_free> {
  group() = default;
  // Takes ownership of g.
  explicit group(MPI_Group g) {
    *out() = g;
  }

  int size() const {
    int n;
    test(MPI_Group_size(*this, &n));
    return n;
  }

  bool diff(const group & other) const {
    int r;
    test(MPI_Group_compare(*this, other, &r));
    return r != MPI_IDENT;
  }

  static group world() {
    group ret;
    test(MPI_Comm_group(MPI_COMM_WORLD, ret.out()));
    return ret;
  }
};

struct comm : detail::unique<MPI_Comm_free> {
  static comm dup(MPI_Comm c0) {
    comm ret;
    test(MPI_Comm_dup(c0, ret.out()));
    return ret;
  }
  static comm create(MPI_Comm c0, MPI_Group g) {
    comm ret;
    test(MPI_Comm_create(c0, g, ret.out()));
    return ret;
  }
  static comm split(MPI_Comm c0, int c, int k = 0) {
    comm ret;
    test(MPI_Comm_split(c0, c, k, ret.out()));
    return ret;
  }
};

struct datatype : detail::unique<MPI_Type_free> {
  datatype() = default;
  template<class F>
  explicit datatype(F && f) {
    auto & d = *out();
    std::forward<F>(f)(d);
    // The pointer really shouldn't be necessary, but this usage is correct
    // even if MPI writes through it.
    test(MPI_Type_commit(&d));
  }
};

struct op : detail::unique<MPI_Op_free> {
  op() = default;
  explicit op(MPI_User_function f, bool comm = true) {
    util::mpi::test(MPI_Op_create(f, comm, out()));
  }
};

// This is a workaround for a bug in Cray MPICH.
#define FLECSI_CRAY_MPICH_WORKAROUND(d)                                        \
  (MPI_CXX_##d == MPI_DATATYPE_NULL ? MPI_C_##d : MPI_CXX_##d)

// NB: OpenMPI's predefined handles are not constant expressions.
template<class TYPE>
auto
maybe_static() {
  using namespace std;
  static_assert(is_same_v<TYPE, remove_cv_t<remove_reference_t<TYPE>>>);
  // List is from MPI 3.2 draft.
  // TIP: Specializations would collide for, say, int32_t==int.
  if constexpr(is_arithmetic_v<TYPE>) { // save on template instantiations
    if constexpr(is_same_v<TYPE, char>)
      return MPI_CHAR;
    else if constexpr(is_same_v<TYPE, short>)
      return MPI_SHORT;
    else if constexpr(is_same_v<TYPE, int>)
      return MPI_INT;
    else if constexpr(is_same_v<TYPE, long>)
      return MPI_LONG;
    else if constexpr(is_same_v<TYPE, long long>)
      return MPI_LONG_LONG;
    else if constexpr(is_same_v<TYPE, signed char>)
      return MPI_SIGNED_CHAR;
    else if constexpr(is_same_v<TYPE, unsigned char>)
      return MPI_UNSIGNED_CHAR;
    else if constexpr(is_same_v<TYPE, unsigned short>)
      return MPI_UNSIGNED_SHORT;
    else if constexpr(is_same_v<TYPE, unsigned>)
      return MPI_UNSIGNED;
    else if constexpr(is_same_v<TYPE, unsigned long>)
      return MPI_UNSIGNED_LONG;
    else if constexpr(is_same_v<TYPE, unsigned long long>)
      return MPI_UNSIGNED_LONG_LONG;
    else if constexpr(is_same_v<TYPE, float>)
      return MPI_FLOAT;
    else if constexpr(is_same_v<TYPE, double>)
      return MPI_DOUBLE;
    else if constexpr(is_same_v<TYPE, long double>)
      return MPI_LONG_DOUBLE;
    else if constexpr(is_same_v<TYPE, wchar_t>)
      return MPI_WCHAR;
#ifdef INT8_MIN
    else if constexpr(is_same_v<TYPE, int8_t>)
      return MPI_INT8_T;
    else if constexpr(is_same_v<TYPE, uint8_t>)
      return MPI_UINT8_T;
#endif
#ifdef INT16_MIN
    else if constexpr(is_same_v<TYPE, int16_t>)
      return MPI_INT16_T;
    else if constexpr(is_same_v<TYPE, uint16_t>)
      return MPI_UINT16_T;
#endif
#ifdef INT32_MIN
    else if constexpr(is_same_v<TYPE, int32_t>)
      return MPI_INT32_T;
    else if constexpr(is_same_v<TYPE, uint32_t>)
      return MPI_UINT32_T;
#endif
#ifdef INT64_MIN
    else if constexpr(is_same_v<TYPE, int64_t>)
      return MPI_INT64_T;
    else if constexpr(is_same_v<TYPE, uint64_t>)
      return MPI_UINT64_T;
#endif
    else if constexpr(is_same_v<TYPE, MPI_Aint>)
      return MPI_AINT;
    else if constexpr(is_same_v<TYPE, MPI_Offset>)
      return MPI_OFFSET;
    else if constexpr(is_same_v<TYPE, MPI_Count>)
      return MPI_COUNT;
    else if constexpr(is_same_v<TYPE, bool>)
      return FLECSI_CRAY_MPICH_WORKAROUND(BOOL);
  }
  else if constexpr(is_same_v<TYPE, complex<float>>)
    return FLECSI_CRAY_MPICH_WORKAROUND(FLOAT_COMPLEX);
  else if constexpr(is_same_v<TYPE, complex<double>>)
    return FLECSI_CRAY_MPICH_WORKAROUND(DOUBLE_COMPLEX);
  else if constexpr(is_same_v<TYPE, complex<long double>>)
    return FLECSI_CRAY_MPICH_WORKAROUND(LONG_DOUBLE_COMPLEX);
  else if constexpr(is_same_v<TYPE, std::byte>)
    return MPI_BYTE;
  // else: void
}

#undef FLECSI_CRAY_MPICH_WORKAROUND

namespace detail {
inline auto &
registry() {
  static auto & fin = finalizer::make([](void * p) {
    const keyval k(MPI_COMM_NULL_COPY_FN, [](MPI_Comm, int, void * a, void *) {
      finalizer::destroy(a);
      return MPI_SUCCESS;
    });
    test(MPI_Comm_set_attr(MPI_COMM_SELF, k, p));
  });
  return fin;
}
} // namespace detail

template<class T>
MPI_Datatype
type() {
  if constexpr(!std::is_void_v<decltype(maybe_static<T>())>)
    return maybe_static<T>();
  else {
    static_assert(bit_assignable_v<T>);
    static const MPI_Datatype ret =
      detail::registry().push(datatype([](MPI_Datatype & data_type) {
        test(MPI_Type_contiguous(sizeof(T), MPI_BYTE, &data_type));
      }));
    return ret;
  }
}
// Use this to restrict to predefined types before MPI_Init:
template<class T,
  class = std::enable_if_t<!std::is_void_v<decltype(maybe_static<T>())>>>
MPI_Datatype
static_type() {
  return maybe_static<T>();
}

template<MPI_User_function F, bool C = true>
MPI_Op
operation() {
  static const MPI_Op ret = detail::registry().push(op(F, C));
  return ret;
}

struct auto_requests {
  auto_requests() = default;
  explicit auto_requests(int n) {
    v.reserve(n);
  }
  auto_requests(auto_requests &&) = default;
  ~auto_requests() {
    test(MPI_Waitall(v.size(), v.data(), MPI_STATUSES_IGNORE));
  }

  auto_requests & operator=(auto_requests a) & {
    v.swap(a.v);
    return *this;
  }

  MPI_Request * operator()() {
    return &v.emplace_back();
  }

  std::vector<MPI_Request> v;
};

// A value still being received.
template<class T>
struct future {
  future() = default;
  future(T t) : t(std::move(t)) {}
  template<class F>
  future(F && f, bool root) : t(root ? T(std::forward<F>(f)()) : T()) {}
  future(future &&) = delete; // data() stability

  T & operator()() & {
    this->req = {}; // this-> avoids Clang bug #62818
    return t;
  }
  T && operator()() && {
    return std::move((*this)());
  }

  T * data() {
    return &t;
  }
  [[nodiscard]] MPI_Request * request() {
    return req();
  }

private:
  T t;
  auto_requests req;
};

/*!
  Convenience function to get basic MPI communicator information.
 */

inline int
size(MPI_Comm comm = MPI_COMM_WORLD) {
  int ret;
  test(MPI_Comm_size(comm, &ret));
  return ret;
}
inline int
rank(MPI_Comm comm = MPI_COMM_WORLD) {
  int ret;
  test(MPI_Comm_rank(comm, &ret));
  return ret;
}

inline auto
info(MPI_Comm comm = MPI_COMM_WORLD) {
  return std::make_pair(rank(comm), size(comm));
} // info

template<auto & M = FLECSI_MPI_C(MPI_Send), class T, class... AA>
void
send(std::span<T> t, const AA &... aa) {
  detail::e2big(t.size());
  test(M(t.data(), t.size(), type<std::remove_const_t<T>>(), aa...));
}
template<auto & M = FLECSI_MPI_C(MPI_Send), class T, class... AA>
void
send(const T & t, const AA &... aa) {
  send<M>(std::span([&t]() -> const auto { // evade borrowed_range check
    if constexpr(bit_assignable_v<T>) {
      static_assert(
        bit_copyable_v<T>, "recv would be ambiguous; send with span");
      return std::span(&t, 1);
    }
    else
      return serial::put_tuple(t);
  }()),
    aa...);
}
template<class T>
MPI_Status
recv(std::span<T> t,
  int src = MPI_ANY_SOURCE,
  int tag = MPI_ANY_TAG,
  MPI_Comm comm = MPI_COMM_WORLD) {
  detail::e2big(t.size());
  MPI_Status ret;
  test(FLECSI_MPI_C(MPI_Recv)(
    t.data(), t.size(), type<T>(), src, tag, comm, &ret));
  return ret;
}
template<class T>
std::pair<T, MPI_Status>
recv(int = MPI_ANY_SOURCE, int = MPI_ANY_TAG, MPI_Comm = MPI_COMM_WORLD);
template<class T>
MPI_Status
recv(T & t,
  int src = MPI_ANY_SOURCE,
  int tag = MPI_ANY_TAG,
  MPI_Comm comm = MPI_COMM_WORLD) {
  if constexpr(bit_assignable_v<T>)
    return recv(std::span(&t, 1), src, tag, comm);
  else {
    MPI_Status ret;
    std::tie(t, ret) = recv<T>(src, tag, comm);
    return ret;
  }
}
template<class T>
std::pair<T, MPI_Status>
recv(int src, int tag, MPI_Comm comm) {
  MPI_Status s;
  return {[&] {
            if constexpr(bit_copyable_v<T>) {
              T ret;
              s = recv(ret, src, tag, comm);
              return ret;
            }
            else {
              MPI_Message m;
              test(MPI_Mprobe(src, tag, comm, &m, &s));
              count_t c;
              test(FLECSI_MPI_C(MPI_Get_count)(&s, MPI_BYTE, &c));
              std::vector<std::byte> v(c);
              test(FLECSI_MPI_C(MPI_Mrecv)(v.data(), c, MPI_BYTE, &m, &s));
              return serial::read(v)->get<T>();
            }
          }(),
    s};
}

template<class T>
void
bcast(std::span<T> t, int root = 0, MPI_Comm comm = MPI_COMM_WORLD) {
  test(FLECSI_MPI_C(MPI_Bcast)(t.data(), t.size(), type<T>(), root, comm));
}

template<class T>
void
bcastv(T & t, int root = 0, MPI_Comm comm = MPI_COMM_WORLD) {
  if constexpr(bit_assignable_v<T>)
    bcast(std::span(&t, 1), root, comm);
  else {
    const bool me = rank(comm) == root;
    std::vector<std::byte> buf;
    if(me)
      buf = serial::put_tuple(t);
    {
      count_t n;
      if(me)
        n = buf.size();
      bcastv(n, root, comm);
      if(!me)
        buf.resize(n);
    }
    bcast(std::span(buf), root, comm);
    if(!me)
      t = serial::read(buf)->get<T>();
  }
}

/// Combine a value from every process.
template<class T>
T
all_reduce(const T & t, MPI_Op op, MPI_Comm comm = MPI_COMM_WORLD) {
  T ret;
  test(MPI_Allreduce(&t, &ret, 1, type<T>(), op, comm));
  return ret;
}

/// Combine values elementwise from every process, in place.
template<class T>
void
all_reduce(std::span<T> s, MPI_Op op, MPI_Comm comm = MPI_COMM_WORLD) {
  detail::e2big(s.size());
  test(FLECSI_MPI_C(MPI_Allreduce)(
    MPI_IN_PLACE, s.data(), s.size(), type<T>(), op, comm));
}

/// Combine a value from lower ranks.
/// \param id identity for \a op
template<class T>
T
exscan(const T & t,
  std::type_identity_t<T> id,
  MPI_Op op,
  MPI_Comm comm = MPI_COMM_WORLD) {
  test(MPI_Exscan(&t, &id, 1, type<T>(), op, comm));
  return id;
}

namespace detail {
template<class R, class = void>
struct make_range {
  // maybe_unused needed due to unused-but-set-error with GCC 9.4
  static decltype(auto) get(R && r, [[maybe_unused]] int n) {
    if constexpr(std::is_invocable_v<R, int>)
      return util::transform_view(util::indices(n), std::forward<R>(r));
    else
      return std::forward<R>(r);
  }
};
template<class T>
decltype(auto)
range(T && t, int n) {
  return make_range<T>::get(std::forward<T>(t), n);
}
template<class F>
struct make_range<F, decltype(void(std::declval<F &>()(1, 1)))> {
  // for backward compatibility:
  // caller should remove second parameter or pass a range.
  static auto get(F && f, int n) {
    // NB: we assume that f is not a temporary in the immediate caller.
    return range([&f, n](int r) -> decltype(auto) { return f(r, n); }, n);
  }
};

template<class R>
using value_type = std::decay_t<decltype(*std::declval<R>().begin())>;
} // namespace detail

/*!
  One-to-All (variable) communication pattern.

  This function uses the FleCSI serialization interface to communicate data
  from the root (rank 0) to all other processes.

  \param r range or functor with signature (rank) or (\b deprecated) (rank,
    size), read/invoked only on the root and in recipient order
  @param comm An MPI communicator.

  \return the value from \a r for this process
 */
template<typename R>
inline auto
one_to_allv(R && r, MPI_Comm comm = MPI_COMM_WORLD) {
  auto [rank, size] = info(comm);
  auto && rng = detail::range(std::forward<R>(r), size);
  using return_type = detail::value_type<decltype(rng)>;

  if constexpr(bit_copyable_v<return_type>) {
    std::vector<return_type> send;
    if(!rank) {
      send.reserve(size);
      std::copy_n(rng.begin(), size, std::back_inserter(send));
    }
    else
      send.resize(1);
    test(MPI_Scatter(send.data(),
      1,
      type<return_type>(),
      rank ? send.data() : MPI_IN_PLACE,
      1,
      type<return_type>(),
      0,
      comm));
    return send.front();
  }
  else {
    std::optional<return_type> mine;
    detail::vector v(size);
    v.skip(); // v.sz used even off-root
    if(rank == 0) {
      auto i = rng.begin();
      mine.emplace(*i);
      ++i;
      for(auto n = size; --n; ++i)
        v.put(*i);
    }

    test(MPI_Scatter(v.sz.data(),
      1,
      type<count_t>(),
      rank ? v.sz.data() : MPI_IN_PLACE,
      1,
      type<count_t>(),
      0,
      comm));
    if(rank)
      v.data.resize(v.sz.front());
    test(FLECSI_MPI_C(MPI_Scatterv)(v.data.data(),
      v.sz.data(),
      v.off.data(),
      MPI_BYTE,
      v.data.data(),
      v.sz.front(),
      MPI_BYTE,
      0,
      comm));

    return rank ? serial::read(v.data)->get<return_type>() : std::move(*mine);
  }
} // one_to_allv

namespace detail {
// We allocate each message separately to control memory usage.
// These two class templates serialize or not with the same interface.
template<class T>
struct bit_message {
  template<class I> // deferred to support prvalues
  explicit bit_message(I && i) : p(new T(*std::forward<I>(i))) {}

  const void * data() const {
    return p.get();
  }
  count_t count() const {
    return 1;
  }
  std::size_t bytes() const {
    return sizeof(T);
  }
  void reset() {
    p.reset();
  }

  static MPI_Datatype type() {
    return mpi::type<T>();
  }

private:
  std::unique_ptr<T> p;
};

template<class T>
struct serial_message {
  template<class I>
  explicit serial_message(I && i)
    : v(serial::put_tuple<T>(*std::forward<I>(i))) {}

  const void * data() const {
    return v.data();
  }
  count_t count() const {
    return v.size();
  }
  std::size_t bytes() const {
    return v.size();
  }
  void reset() {
    decltype(v)().swap(v);
  }

  static MPI_Datatype type() {
    return MPI_BYTE;
  }

private:
  std::vector<std::byte> v;
};
} // namespace detail

/// Send data from root (rank 0) to all others, controlling memory usage.
/// No messages are constructed while data in transit exceeds \a mem
/// (transmission occurs, at least serially, even if it is 0).
/// \param r range or functor with signature (rank) or (\b deprecated) (rank,
///   size), read/invoked only on root and in recipient order
/// \param mem bytes of memory to use before waiting
template<class R>
auto
one_to_alli(R && r, std::size_t mem = 1 << 20, MPI_Comm comm = MPI_COMM_WORLD) {
  const auto [rank, size] = info(comm);
  auto && rng = detail::range(std::forward<R>(r), size);
  using T = detail::value_type<decltype(rng)>;
  using M = std::conditional_t<bit_copyable_v<T>,
    detail::bit_message<T>,
    detail::serial_message<T>>;

  if(!rank) {
    auto it = rng.begin();
    auto ret = *it;
    ++it;
    {
      const auto n = size - 1;
      std::vector<M> val;
      auto_requests areq;
      auto & req = areq.v; // parallel to val
      std::vector<int> done(n);
      std::stack<int> free; // inactive requests
      std::size_t used = 0;
      for(int r = 1; r < size; ++r, ++it) {
        const int i = [&] {
          if(free.empty()) {
            val.emplace_back(it);
            return int(req.size()); // created below
          }
          else {
            const auto ret = free.top();
            free.pop();
            val[ret] = M(it);
            return ret;
          }
        }();
        {
          const auto & v = val[i];
          if(i == int(req.size()))
            req.emplace_back();
          // Discourage buffering (at the cost of needless synchronization):
          test(FLECSI_MPI_C(MPI_Issend)(
            v.data(), v.count(), M::type(), r, 0, comm, &req[i]));
          used += v.bytes();
        }
        while(used > mem) {
          int count;
          test(MPI_Waitsome(
            req.size(), req.data(), &count, done.data(), MPI_STATUSES_IGNORE));
          // Clear data for completed sends:
          for(auto j : std::span(done).first(count)) {
            auto & w = val[j];
            used -= w.bytes();
            w.reset();
            free.push(j);
          }
        }
      }
    }
    return ret;
  }
  else
    return recv<T>(0, 0, comm).first;
}

/*!
  All-to-All (variable) communication pattern.

  This function uses the FleCSI serialization interface with a packing
  callable object to communicate data from each process to every other.

  \param r range or functor with signature (rank) or (\b deprecated) (rank,
    size), read/invoked in recipient order
  @param comm An MPI communicator.

  \return a \c std::vector of the values for this process from each source
    \a r
 */

template<typename R>
inline auto
all_to_allv(R && r, MPI_Comm comm = MPI_COMM_WORLD) {
  auto [rank, size] = info(comm);
  auto && rng = detail::range(std::forward<R>(r), size);
  using return_type = detail::value_type<decltype(rng)>;

  std::vector<return_type> result;
  result.reserve(size);
  if constexpr(bit_copyable_v<return_type>) {
    std::copy_n(rng.begin(), size, std::back_inserter(result));
    test(MPI_Alltoall(MPI_IN_PLACE,
      0,
      MPI_DATATYPE_NULL,
      result.data(),
      1,
      type<return_type>(),
      comm));
  }
  else {
    detail::vector recv(size);
    std::optional<return_type> mine;
    {
      detail::vector send(size);

      {
        auto i = rng.begin();
        for(int r = 0; r < size; ++r, ++i) {
          if(r == rank) {
            mine.emplace(*i);
            send.skip();
          }
          else
            send.put(*i);
        } // for
      }

      recv.sz.resize(size);
      test(MPI_Alltoall(send.sz.data(),
        1,
        type<count_t>(),
        recv.sz.data(),
        1,
        type<count_t>(),
        comm));

      {
        int o = 0;
        for(const auto n : recv.sz) {
          recv.off.push_back(o);
          o += n;
        }
        recv.data.resize(o);
      }

      test(FLECSI_MPI_C(MPI_Alltoallv)(send.data.data(),
        send.sz.data(),
        send.off.data(),
        MPI_BYTE,
        recv.data.data(),
        recv.sz.data(),
        recv.off.data(),
        MPI_BYTE,
        comm));
    }

    const std::byte * const p = recv.data.data();
    for(int r = 0; r < size; ++r) {
      if(r == rank)
        result.push_back(std::move(*mine));
      else {
        auto q = p + recv.off[r];
        result.push_back(serial::scan(q).get<return_type>());
      }
    } // for
  }

  return result;
} // all_to_allv

template<class T>
std::vector<T> concatv(const std::vector<T> &,
  std::optional<int> = {},
  MPI_Comm = MPI_COMM_WORLD);

template<typename T>
std::vector<T> // empty if not on root
gatherv(const T & t,
  std::optional<int> root = {},
  MPI_Comm comm = MPI_COMM_WORLD) {
  auto [rank, size] = info(comm);
  std::vector<T> result;
  if constexpr(bit_copyable_v<T> && !std::is_same_v<T, bool>) {
    const auto typ = type<T>();
    if(!root || rank == root)
      result.resize(size);
    test([&](auto... aa) {
      return root ? MPI_Gather(aa..., *root, comm) : MPI_Allgather(aa..., comm);
    }(&t, 1, typ, result.data(), 1, typ));
  }
  else {
    const std::vector<std::byte> recv =
      concatv(serial::put_tuple(t), root, comm);
    if(!root || rank == root)
      result = serial::read(recv)->get_vector<T>(size);
  }
  return result;
}

/*!
  All gather communication pattern implemented using MPI_Allgather. This
  function is convenient for passing more complicated types. Otherwise,
  it may make more sense to use MPI_Allgather directly.

  This function uses the FleCSI serialization interface to copy data from
  every process to every other.

  @tparam T serializable data type

  @param t object to send
  @param comm An MPI communicator.

  \return all \a t values
 */
template<typename T>
std::vector<T>
all_gatherv(const T & t, MPI_Comm comm = MPI_COMM_WORLD) {
  return gatherv(t, {}, comm);
} // all_gatherv

template<class T>
std::vector<T>
concatv(const std::vector<T> & v, std::optional<int> root, MPI_Comm comm) {
  auto [rank, size] = info(comm);
  std::vector<T> result;
  if constexpr(bit_copyable_v<T> && !std::is_same_v<T, bool>) {
    const auto typ = type<T>();
    const auto sz = gatherv(static_cast<count_t>(v.size()), root, comm);
    std::vector<offset_t> off;
    if(!root || rank == root) {
      off.resize(size);
      std::partial_sum(sz.begin(), sz.end() - 1, off.begin() + 1);
      result.resize(off.back() + sz.back());
    }
    test([&](auto... aa) {
      return root ? FLECSI_MPI_C(MPI_Gatherv)(aa..., *root, comm)
                  : FLECSI_MPI_C(MPI_Allgatherv)(aa..., comm);
    }(v.data(), v.size(), typ, result.data(), sz.data(), off.data(), typ));
  }
  else {
    const std::vector<std::byte> recv =
      concatv(serial::put_tuple(v), root, comm);
    if(!root || rank == root) {
      serial::read s(recv);
      for(int i = 0; i < size; ++i)
        // Use the (obvious) internal layout:
        for(decltype(recv)::size_type n = *s; n--;)
          result.push_back(*s);
    }
  }
  return result;
}

/// \}
} // namespace mpi
} // namespace util
} // namespace flecsi

#endif
