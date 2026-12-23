// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_UTIL_SERIALIZE_HH
#define FLECSI_UTIL_SERIALIZE_HH

#include <cstddef>
#include <cstring> // memcpy
#include <map>
#include <set>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility> // declval
#include <vector>

#include "constant.hh"
#include <flecsi/flog.hh>

namespace flecsi {
namespace util {
namespace serial {
/// \defgroup serial Serialization
/// Serialization without default constructibility.
/// Supported types:
/// - any default-constructible, trivially-move-assignable, non-pointer type
/// - any type that supports the Legion return-value serialization interface
/// - \c std::string
/// - any type with an appropriate specialization of \c traits or \c convert
/// - any \c std::pair, \c std::tuple, \c std::array, \c std::vector,
///   \c std::set, \c std::map, \c std::unordered_map of a supported type
///
/// \ns{util::serial}.
/// \ingroup utils
/// \{

// Similar to that in GNU libc.  NB: memcpy has no alignment requirements.
inline void
mempcpy(std::byte *& d, const void * s, std::size_t n) {
  std::memcpy(d, s, n);
  d += n;
}
// For size precalculation:
inline void
mempcpy(std::size_t & x, const void *, std::size_t n) {
  x += n;
}

struct count;
struct emit;
struct scan;

/// Extension point for serialization.
/// Usually \c put is simply one function template.
/// The primary template is not really a complete type.
/// \tparam T object type
/// \tparam E unused SFINAE hook (\b deprecated: use constraints)
template<class T, class E = void>
struct traits
#ifdef DOXYGEN
{
  /// Compute an object's size, used if `get(const std::byte *&)` is declared.
  static void put(std::size_t &, const T &);
  /// Serialize an object, used if `get(const std::byte *&)` is declared.
  static void put(std::byte *& p, const T &);
  /// Serialize an object, used if `get(scan)` is declared.
  static void put(count, const T &);
  /// Serialize an object, used if `get(scan)` is declared.
  static void put(emit, const T &);

  /// Reconstruct an object.
  /// \deprecated Declare with \c scan instead.
  static T get(const std::byte *&);
  /// Reconstruct an object.
  static T get(scan);
}
#endif
;

template<class T>
concept new_traits =
  !std::is_same_v<decltype(traits<T>::get), T(const std::byte *&)>;

template<class T>
struct arrow : T {
  using T::T;
  const T * operator->() const {
    return this;
  }
  T * operator->() {
    return this;
  }
};
/// Interface accessible with `*` or `->`.
template<class D, class T>
struct with_arrow {
  /// Create an interface for this object.
  T operator*() {
    return d().state();
  }
  /// Call a single \p I function.
  arrow<T> operator->() {
    return d().state();
  }

private:
  D & d() {
    return static_cast<D &>(*this);
  }
};

/// A span to be read or written for serialization.
template<class T, class I>
struct span : with_arrow<span<T, I>, I> {
  /// Construct from a buffer.
  span(std::span<T> s) : p(s.data()), e(s.data() + s.size()) {}
  /// Movable.
  span(span && s) noexcept
    : p(std::exchange(s.p, {})), e(std::exchange(s.e, {})) {}
  /// Checks for complete usage with \c flog_assert.
  ~span() {
    flog_assert(!*this, "wrong serialized size");
  }
  span & operator=(span s) & noexcept {
    std::swap(p, s.p);
    std::swap(e, s.e);
    return *this;
  }

  auto & state() {
    return p;
  }

protected:
  explicit operator bool() const {
    return p != e;
  }

  T * p;

private:
  T * e;
};

/// The common interface for serializing.
template<class D>
struct put_base {
  /// Indicates whether writing (not just counting) is occurring.
  static constexpr bool data = std::is_same_v<D, emit>;

  /// Add an object.
  template<class T>
  void operator()(const T & t) const {
    using C = traits<T>;
    if constexpr(new_traits<T>)
      C::put(d(), t);
    else
      C::put(d().state(), t);
  }
  /// Add a span of data.
  void span(std::span<const std::byte> s) const {
    mempcpy(d().state(), s.data(), s.size());
  }

private:
  const D & d() const {
    return static_cast<const D &>(*this);
  }
};

/// Counts bytes for serialization.
struct count : put_base<count> {
  /// Increases the given count.
  count(std::size_t & n) : n(&n) {}

  /// Allocate bytes.
  /// \param f nullary function returning count
  /// \sa emit::advance
  void advance(auto && f) const {
    *n += f();
  }

  auto & state() const {
    return *n;
  }

private:
  std::size_t * n;
};
/// Counts bytes for serialization.
struct total : with_arrow<total, count> {
  /// Get the total size.
  std::size_t operator+() const {
    return n;
  }

  auto & state() {
    return n;
  }

private:
  std::size_t n = 0;
};

/// Serializes successive objects.
struct emit : put_base<emit> {
  /// Indicates that writing is occurring.
  static constexpr bool data = true;

  /// Advances the given pointer on write.
  emit(std::byte *& p) : p(&p) {}

  /// Use bytes.
  /// \param f function of `std::byte*` returning count
  void advance(auto && f) const {
    *p += f(+*p);
  }

  auto & state() const {
    return *p;
  }

private:
  std::byte ** p;
};
/// Serializes into a span of bytes.
struct write : span<std::byte, emit> {
  using span::span;

  /// Serialize into a buffer.
  /// \param f callable with \c count or \c emit
  template<class F>
  static std::vector<std::byte> buffer(F && f) {
    total t;
    f(*t);
    std::vector<std::byte> ret(+t);
    std::forward<F>(f)(*write(ret));
    return ret;
  }
};

/// Deserializes successive objects.
struct scan {
  /// Advances the given pointer on read.
  scan(const std::byte *& p) : p(&p) {}

  /// Reconstruct the next object.
  template<class T>
  T get() const {
    using U = std::remove_const_t<T>;
    using C = traits<U>;
    if constexpr(new_traits<U>)
      return C::get(*this);
    else
      return C::get(*p);
  }
  /// Convert to the next object.
  template<class T>
  operator T() const {
    return get<T>();
  }

  /// Consume bytes.
  /// \return range consumed
  std::span<const std::byte> span(std::size_t n) {
    const auto p0 = *p; // work around GCC #65866
    return {p0, *p += n};
  }

  /// Construct a tuple of objects.
  template<class... TT>
  auto get_tuple() const {
    return std::tuple<TT...>{get<TT>()...};
  }
  template<class T>
  auto get_vector(std::vector<T>::size_type n) const {
    std::vector<T> ret;
    ret.reserve(n);
    while(n--)
      ret.push_back(get<T>());
    return ret;
  }
  /// Construct a \c std::vector from a size and then elements.
  /// \tparam S size type
  template<class T, class S = typename std::vector<T>::size_type>
  auto get_vector() const {
    return get_vector<T>(get<S>());
  }

  /// Use bytes.
  /// \param f function of `const std::byte*` returning count
  void advance(auto && f) {
    *p += f(+*p);
  }

private:
  const std::byte ** p;
};
/// Deserializes a span of bytes.
struct read : span<const std::byte, scan> {
  using span::span;

  /// Whether any bytes remain to deserialize.
  /// \note Objects of unit types might occupy 0 bytes.
  using span::operator bool;
};

/// Store objects and advance past their serialized form.
/// \tparam P \c std::size_t for calculating sizes, or `std::byte*` for actual
///   serialization
/// \param p pointer or size
/// \param tt objects
/// \deprecated Use \c write.
template<class... TT, class P>
[[deprecated("use emit")]] void
put(P & p, const TT &... tt) {
  std::conditional_t<std::is_same_v<P, std::byte *>, emit, count> x(p);
  (x(tt), ...);
}
/// Compute the serialized size of a fixed set of objects.
template<class... TT>
std::size_t
size(const TT &... tt) {
  total c;
  ((*c)(tt), ...);
  return +c;
}
/// Reconstruct an object, advancing past its serialized form.
/// \deprecated Use \c scan::get.
template<class T>
[[deprecated("use scan::get")]] T
get(const std::byte *& p) {
  return scan(p).get<T>();
}

/// Serialize into a buffer.
/// \param f a function that accepts an argument for \c put
/// \deprecated Use \c write::buffer.
template<class F>
[[deprecated("use write::buffer")]] std::vector<std::byte>
buffer(F && f) {
  return write::buffer([&](auto w) { f(w.state()); });
}

/// Aggregate helper that converts to any type via \c get.
/// \deprecated Use \c scan or \c read.
struct cast {
  /// The pointer from which to \c get.
  const std::byte *&p,
    /// The pointer at which to end deserialization, if known.
    *e = nullptr;
  ~cast() {
    flog_assert(!e || p == e, "Wrong deserialization size");
  }
  template<class T>
  [[deprecated("use scan or read")]]
  T get() const {
    return serial::get<T>(p);
  }
  template<class T>
  [[deprecated("use scan or read")]] operator T() const {
    return get<T>();
  }
};

/// Get a single object.
/// \param p may be an rvalue
/// \deprecated Use \c scan::get (via a \c read if the size is known).
template<class T>
[[deprecated("use scan::get")]] T
get1(const std::byte * p) {
  return get<T>(p);
}

/// Serialize a fixed set of objects into a buffer.
/// Reconstruct with \c scan::get_tuple via \c read.
template<class... TT>
auto
put_tuple(const TT &... tt) {
  return write::buffer([&](auto w) { (w(tt), ...); });
}
/// Construct a tuple of objects.
/// \param e pointer to end of representation, if known
/// \deprecated Use \c scan::get_tuple, perhaps via \c read.
template<class... TT>
[[deprecated("use scan::get_tuple")]] auto
get_tuple(const std::byte * p, const std::byte * e = nullptr) {
  return cast{p, e}, scan(p).get_tuple<TT...>();
}

/// \deprecated Use \c scan::get_vector.
template<class T, class S = typename std::vector<T>::size_type>
[[deprecated("use scan::get_vector")]] auto
get_vector(const std::byte *& p) {
  return scan(p).get_vector<T, S>();
}

namespace detail {
template<class T>
struct container {
  static void put(auto w, const T & c) {
    w(c.size());
    for(const typename T::value_type & t : c)
      w(t);
  }
  static T get(scan s) {
    T ret;
    for(auto n = s.get<typename T::size_type>(); n--;)
      ret.insert(s.get<typename T::value_type>());
    return ret;
  }
};
} // namespace detail

/// \}
} // namespace serial

// Unfortunately, std::tuple<int> is not trivially copyable, so check more:
template<class T>
constexpr bool bit_assignable_v =
  std::is_trivially_copy_assignable_v<T> ||
  (std::is_copy_assignable_v<T> && std::is_trivially_copy_constructible_v<T>);
template<class T>
constexpr bool bit_copyable_v =
  std::is_default_constructible_v<T> && bit_assignable_v<T>;

namespace serial {
/// \addtogroup serial
/// \{

template<class T>
  requires bit_copyable_v<T>
struct traits<T> {
  static_assert(!std::is_pointer_v<T>, "Cannot serialize pointers");
  static void put(auto w, const T & t) {
    w.span(std::as_bytes(std::span(&t, 1)));
  }
  static T get(scan s) {
    T ret;
    const auto d = s.span(sizeof ret);
    // Suppress -Wclass-memaccess: the default constructor needn't be trivial!
    std::memcpy(static_cast<void *>(&ret), d.data(), d.size());
    return ret;
  }
};
template<class T, class U>
  requires(!bit_copyable_v<std::pair<T, U>>)
struct traits<std::pair<T, U>> {
  static_assert(!std::is_reference_v<T> && !std::is_reference_v<U>,
    "cannot serialize references");
  using type = std::pair<T, U>;
  static void put(auto w, const type & v) {
    w(v.first);
    w(v.second);
  }
  static type get(scan s) {
    return {s.get<T>(), s.get<U>()};
  }
};
template<class... TT>
  requires(!bit_copyable_v<std::tuple<TT...>>)
struct traits<std::tuple<TT...>> {
  static_assert((!std::is_reference_v<TT> && ...),
    "cannot serialize references");
  using type = std::tuple<TT...>;
  static void put(auto w, const type & t) {
    std::apply([&w](const TT &... xx) { (w(xx), ...); }, t);
  }
  static type get(scan s) {
    return type{s.get<TT>()...};
  }
};
template<class T, std::size_t N>
  requires(!bit_copyable_v<std::array<T, N>>)
struct traits<std::array<T, N>> {
  using type = std::array<T, N>;
  static void put(auto w, const type & a) {
    for(auto e : a) {
      w(e);
    }
  }

private:
  template<std::size_t... I>
  static type make_array(scan s, std::index_sequence<I...>) {
    return {(void(I), s.get<T>())...};
  }

public:
  static type get(scan s) {
    return make_array(s, std::make_index_sequence<N>());
  }
};
template<class T>
struct traits<std::vector<T>> : detail::container<std::vector<T>> {
  using type = std::vector<T>;
  static type get(scan s) {
    return s.get_vector<T>();
  }
};
template<class T>
struct traits<std::set<T>> : detail::container<std::set<T>> {};
template<class K, class V>
struct traits<std::map<K, V>> : detail::container<std::map<K, V>> {};
template<class K, class V>
struct traits<std::unordered_map<K, V>>
  : detail::container<std::unordered_map<K, V>> {};
template<>
struct traits<std::string> {
  static void put(auto w, const std::string & s) {
    w(s.size());
    w.span(std::as_bytes(std::span(s)));
  }
  static std::string get(scan s) {
    const auto d = s.span(s.get<std::string::size_type>());
    return {reinterpret_cast<const char *>(d.data()), d.size()};
  }
};

// Adapters for other protocols:

/// Convenience for stateless types.
/// Derive their specialization of \c traits from it.
/// \tparam T default-constructible type with no significant state
template<class T>
struct value {
  using type = T;
  /// Do nothing.
  static void put(auto &&, const T &) {}
  /// Construct an object.
  /// \return `T()`
  static T get(scan) {
    return T();
  }
};

// This works even without Legion:
template<class T>
  requires requires(const T t) {
    t.legion_buffer_size();
    requires !bit_copyable_v<T>;
  }
struct traits<T> {
  static void put(auto w, const T & t) {
    w.advance([&](auto... p) {
      if constexpr(sizeof...(p))
        return t.legion_serialize(p...);
      else
        return t.legion_buffer_size();
    });
  }
  static T get(scan s) {
    T ret;
    s.advance([&](const std::byte * p) { return ret.legion_deserialize(p); });
    return ret;
  }
};

/// Defines a serialization in terms of a representation type.
/// The primary template is not really a complete type.
/// \tparam T object type
/// \deprecated Use \c traits.
template<class T>
struct convert
#ifdef DOXYGEN
{
  /// Convert an object.
  /// \return a serializable type
  static R put(const T &);
  /// Get the serialized size of an object.
  /// This interface is optional; \c put will be called twice in its absence.
  static std::size_t size(const T &);
  /// Reconstruct an object.
  /// \param r reconstructed object returned from \c put
  static T get(R && r);
}
#endif
;
// TODO: use requires instead
template<class T, class = void>
struct convert_traits : convert<T> {
  static std::size_t size(const T & t) {
    return serial::size(convert<T>::put(t));
  }
};
template<class T>
struct convert_traits<T, decltype(void(convert<T>::size))> : convert<T> {};
template<class T>
struct traits<T, decltype(void(convert<T>::put))> {
  using Convert = convert_traits<T>;
  static void put(auto w, const T & t) {
    if constexpr(w.data)
      w(Convert::put(t));
    else
      w.advance([&] { return Convert::size(t); });
  }
  static T get(scan s) {
    return Convert::get(
      s.get<std::remove_cvref_t<decltype(Convert::put(std::declval<T>()))>>());
  }
};

/// \}
} // namespace serial
} // namespace util
} // namespace flecsi

#endif
