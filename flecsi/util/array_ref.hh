// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_UTIL_ARRAY_REF_HH
#define FLECSI_UTIL_ARRAY_REF_HH

#include <array>
#include <cassert>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include "flecsi/util/common.hh"
#include "flecsi/util/target.hh"

namespace flecsi {
namespace util {
/// \addtogroup ranges Ranges
/// Range and iterator tools, mostly backported from the standard library.
/// \ingroup utils
/// \{

/// A workalike for std::span from C++20 (only dynamic-extent, without ranges
/// support).
/// \gpu.
template<class T>
struct span {
  using element_type = T;
  using value_type = std::remove_cv_t<T>;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  using pointer = T *;
  using const_pointer = const T *;
  using reference = T &;
  using const_reference = const T &;

  using iterator = pointer; // implementation-defined
  using reverse_iterator = std::reverse_iterator<iterator>;

  KOKKOS_INLINE_FUNCTION constexpr span() noexcept : span(nullptr, nullptr) {}
  KOKKOS_INLINE_FUNCTION constexpr span(pointer p, size_type sz)
    : span(p, p + sz) {}
  KOKKOS_INLINE_FUNCTION constexpr span(pointer p, pointer q) : p(p), q(q) {}
  template<std::size_t N>
  KOKKOS_INLINE_FUNCTION constexpr span(element_type (&a)[N]) : span(a, N) {}
  /// \warning Destroying \a C leaves this object dangling if it owns its
  ///   elements.  This implementation does not check for "borrowing".
  template<class C,
    class = std::enable_if_t<std::is_convertible_v<
      std::remove_pointer_t<decltype(void(std::size(std::declval<C &&>())),
        std::data(std::declval<C &&>()))> (*)[],
      T (*)[]>>>
  KOKKOS_INLINE_FUNCTION constexpr span(C && c)
    : span(std::data(c), std::size(c)) {}
  KOKKOS_INLINE_FUNCTION constexpr iterator begin() const noexcept {
    return p;
  }

  KOKKOS_INLINE_FUNCTION constexpr iterator end() const noexcept {
    return q;
  }

  KOKKOS_INLINE_FUNCTION constexpr reverse_iterator rbegin() const noexcept {
    return reverse_iterator(end());
  }

  KOKKOS_INLINE_FUNCTION constexpr reverse_iterator rend() const noexcept {
    return reverse_iterator(begin());
  }

  KOKKOS_INLINE_FUNCTION constexpr reference front() const {
    return *begin();
  }

  KOKKOS_INLINE_FUNCTION constexpr reference back() const {
    return end()[-1];
  }

  KOKKOS_INLINE_FUNCTION constexpr reference operator[](size_type i) const {
    return begin()[i];
  }

  KOKKOS_INLINE_FUNCTION constexpr pointer data() const noexcept {
    return begin();
  }

  // FIXME: Spurious overflow for extremely large ranges
  KOKKOS_INLINE_FUNCTION constexpr size_type size() const noexcept {
    return end() - begin();
  }

  KOKKOS_INLINE_FUNCTION constexpr size_type size_bytes() const noexcept {
    return sizeof(element_type) * size();
  }

  KOKKOS_INLINE_FUNCTION constexpr bool empty() const noexcept {
    return begin() == end();
  }

  KOKKOS_INLINE_FUNCTION constexpr span first(size_type n) const {
    return {begin(), n};
  }

  KOKKOS_INLINE_FUNCTION constexpr span last(size_type n) const {
    return {end() - n, n};
  }
  KOKKOS_INLINE_FUNCTION constexpr span subspan(size_type i,
    size_type n = -1) const {
    return {begin() + i, n == size_type(-1) ? size() - i : n};
  }

private:
  pointer p, q;
};

template<class C>
span(C &) -> span<typename C::value_type>;
template<class C>
span(const C &) -> span<const typename C::value_type>;

/// Copy a span into a std::vector.
template<class T>
auto
to_vector(span<T> s) {
  // Work around GCC<8 having no deduction guide for vector:
  return std::vector<typename span<T>::value_type>(s.begin(), s.end());
}

/// \cond core

/// A non-owning minimal std::vector interface backed by a fixed-size array.
/// \warning The destructor does not destroy any elements; call \c clear first
///   or call \c size to discover how many to destroy later.
template<class T>
struct vector_ref {
private:
  using span = util::span<T>;

public:
  using value_type = typename span::value_type;
  using size_type = typename span::size_type;
  using difference_type = typename span::difference_type;
  using reference = typename span::reference;
  using const_reference = typename span::const_reference;
  using pointer = typename span::pointer;
  using const_pointer = typename span::const_pointer;
  using iterator = typename span::iterator;
  using const_iterator = const_pointer; // std::span lacks this in C++20
  using reverse_iterator = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  /// Wrap an array.  Elements past the size are taken to be out of lifetime.
  /// \param s underlying array
  /// \param sz number of existing elements
  constexpr vector_ref(span s = {}, size_type sz = 0)
    : s(s), e(s.begin() + sz) {}

  constexpr void assign(size_type n, const value_type & v) {
    reserve(n);
    clear();
    while(n--)
      append(v);
  }
  template<class I, class = std::enable_if_t<!std::is_integral_v<I>>>
  constexpr void assign(I a, I b) {
    clear();
    for(; a != b; ++a)
      append(*a);
  }

  constexpr reference at(size_type i) const {
    if(i >= size())
      throw std::out_of_range("vector_ref::at");
    return (*this)[i];
  }
  constexpr reference operator[](size_type i) const {
    return s[i];
  }
  constexpr reference front() const {
    return *begin();
  }
  constexpr reference back() const {
    return end()[-1]; // not s.back()!
  }

  constexpr pointer data() const noexcept {
    return s.data();
  }

  constexpr iterator begin() const noexcept {
    return s.begin();
  }
  constexpr const_iterator cbegin() const noexcept {
    return begin();
  }
  constexpr iterator end() const noexcept {
    return e;
  }
  constexpr const_iterator cend() const noexcept {
    return end();
  }

  constexpr reverse_iterator rbegin() const noexcept {
    return reverse_iterator(end());
  }
  constexpr const_reverse_iterator crbegin() const noexcept {
    return rbegin();
  }
  constexpr reverse_iterator rend() const noexcept {
    return reverse_iterator(begin());
  }
  constexpr const_reverse_iterator crend() const noexcept {
    return rend();
  }

  constexpr bool empty() const noexcept {
    return begin() == end();
  }
  // FIXME: Spurious overflow for inordinately large containers
  constexpr size_type size() const noexcept {
    return end() - begin();
  }
  constexpr size_type max_size() const noexcept {
    return capacity();
  }
  constexpr void reserve(size_type n) {
    if(n > capacity())
      throw std::length_error("vector_ref overfull");
  }
  constexpr size_type capacity() const noexcept {
    return s.size();
  }
  constexpr void shrink_to_fit() noexcept {}

  constexpr void clear() noexcept {
    while(!empty())
      pop_back();
  }

  constexpr iterator insert(const_iterator ci, const value_type & v) {
    return put(ci, v);
  }
  constexpr iterator insert(const_iterator ci, value_type && v) {
    return put(ci, std::move(v));
  }
  iterator insert(const_iterator ci, size_type n, const value_type & v) {
    reserve(size() + n);
    const iterator i = write(ci);
    const size_type mv = e - i, nf = std::min(n, mv);
    std::uninitialized_fill_n(e, n - nf, v); // fill the gap first
    slide(i, n);
    std::fill_n(i, nf, v);
    return i;
  }
  template<class I, class = std::enable_if_t<!std::is_integral_v<I>>>
  iterator insert(const_iterator ci, I a, I b) {
    const iterator i = write(ci);
    if constexpr(std::is_base_of_v<std::forward_iterator_tag,
                   typename std::iterator_traits<I>::iterator_category>) {
      const size_type n = std::distance(a, b);
      reserve(size() + n);
      const auto mid = std::next(a, std::min<size_type>(e - i, n));
      std::uninitialized_copy(mid, b, e); // fill the gap first
      slide(i, n);
      std::copy(a, mid, i);
    }
    else { // no size available
      const iterator m = e;
      for(; a != b; ++a)
        append(*a);
      std::rotate(i, m, e);
    }
    return i;
  }
  constexpr void push_back(const value_type & v) {
    append(v);
  }
  constexpr void push_back(value_type && v) {
    append(std::move(v));
  }
  constexpr void pop_back() {
    (--e)->~value_type();
  }

  constexpr void resize(size_type n) {
    reserve(n);
    auto sz = size();
    struct cleanup {
      vector_ref & v;
      size_type sz0;
      bool fail = true;
      ~cleanup() {
        if(fail)
          v.resize(sz0);
      }
    } guard = {*this, sz};

    for(; sz > n; --sz)
      pop_back();
    // uninitialized_value_construct isn't constexpr:
    for(; sz < n; ++sz, ++e)
      new(e) value_type();
    guard.fail = false;
  }

  constexpr void swap(vector_ref & v) noexcept {
    std::swap(s, v.s);
    std::swap(e, v.e);
  }

private:
  template<class U>
  constexpr void append(U && u) {
    if(e == s.end())
      throw std::length_error("vector_ref full");
    new(e) value_type(std::forward<U>(u));
    ++e; // on success only
  }
  template<class U>
  constexpr iterator put(const_iterator ci, U && u) {
    const iterator i = write(ci);
    if(i == end())
      append(std::forward<U>(u));
    else {
      reserve(size() + 1);
      slide(i, 1);
      *i = std::forward<U>(u);
    }
    return i;
  }
  // Move elements to make space for n elements starting from i.  [end(),i+n)
  // must already have been populated for exception safety; end() is adjusted
  // here.  Note that std::uninitialized_move is not constexpr.
  void slide(iterator i, size_type n) {
    if(!n)
      return; // std::move_backward doesn't allow no-op usage
    const size_type mv = e - i, nun = std::min(n, mv);
    // Move some elements into the uninitialized space:
    const iterator um = e - nun;
    e += n - nun; // the caller already filled the gap
    std::uninitialized_move_n(um, nun, um + n);
    e += nun; // even in case of subsequent failure
    std::move_backward(i, um, um + n); // never writes past the original e
  }
  constexpr static iterator write(const_iterator i) {
    return const_cast<iterator>(i);
  }

  span s;
  iterator e; // past the last existing element
};

/// \endcond

// In these classes, the dimensions of a multidimensional array are labeled
// with integers starting with 0 for the least-significant index, which
// chooses among elements that are adjacent in memory.  Note that C arrays are
// declared and used in the other order:
//   int x[/* length 2 */][/* length 1 */][/* length 0 */];
// and that std::extent<decltype(x)/*,0*/> is length #2.
// (It's undefined to use these views with a truly multidimensional array.)

namespace detail {
/// A multi-dimensional view of an array.
/// \gpu.
template<class T, Dimension D>
struct mdbase {
  static_assert(D > 0);
  using size_type = std::size_t;

  /// The element type.
  using element_type = T;
  /// The unqualified value type.
  using value_type = std::remove_cv_t<T>;

  /// Construct a view of a one-dimensional array.
  /// Here, `x` and `y` are analogous:\code
  /// int x[2][3][4],y0[2*3*4];
  /// mdbase<int,3> y(y0,{4,3,2});
  /// \endcode
  /// \param p pointer to first element of (sub)array
  /// \param sz sizes, least significant first
  template<typename U = size_type,
    typename = std::enable_if_t<std::is_convertible_v<U, size_type>>>
  constexpr mdbase(T * p, std::array<U, D> sz) noexcept
    : mdbase(p,
        [sz = std::apply(
           [](auto &&... a) { return std::array<size_type, D>{a...}; },
           sz)]() mutable {
          for(int d = 1; d < D; ++d) // premultiply to convert to strides
            sz[d] *= sz[d - 1];
          return sz.data();
        }()) {}

  /// Get one size of the view.
  /// \param i dimension (0 for least significant)
  constexpr size_type length(Dimension i) const noexcept {
    return step(i + 1) / step(i);
  }

protected:
  // The plain pointer can copy most data from a higher-dimensional object.
  KOKKOS_INLINE_FUNCTION constexpr mdbase(T * p, const size_type * s) noexcept
    : p(p), strides() {
    for(int d = 0; d < D; d++)
      strides[d] = s[d];
  }

  constexpr size_type step(unsigned short i) const noexcept {
    assert(i <= D);
    return i == 0 ? 1 : strides[i - 1];
  }

  T * p;
  size_type strides[D]; // last element only for bounds checking
};
} // namespace detail

/// A variation of \c mdspan with reversed indices (distinguished by `()`).
template<class T, Dimension D>
struct mdcolex : detail::mdbase<T, D> {
  using mdcolex::mdbase::mdbase;
  using typename mdcolex::mdbase::size_type;

  /// Select an element of the view.
  /// \param inds indices (each smaller than `length(0)`, `length(1)`,
  ///   &hellip;)
  /// \return T&
  template<class... I>
  constexpr decltype(auto) operator()(I... inds) const noexcept {
    static_assert(sizeof...(inds) == D);
    Dimension d = 0;
    size_type i = 0;
    ((assert(size_type(inds) < this->length(d)),
       i += size_type(inds) * this->step(d++)),
      ...); // guarantee evaluation order
    return this->p[i];
  }
};
template<class T, class S, std::size_t D>
mdcolex(T *, std::array<S, D>) -> mdcolex<T, D>;

/// A small, approximate subset of mdspan from C++23.
/// \gpu.
/// \tparam D dimension
template<class T, unsigned short D>
struct mdspan : detail::mdbase<T, D> {
  using mdspan::mdbase::mdbase;
  using typename mdspan::mdbase::size_type;
  friend mdspan<T, D + 1>;

  /// Select a subset of the view.
  /// \param i index (must be smaller than `length(D-1)`)
  /// \return `mdspan<T,D-1>` or `T&` if `D` is 1
  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) operator[](
    size_type i) const noexcept {
    assert(i < this->length(D - 1));
    const auto q = this->p + i * this->step(D - 1);
    if constexpr(D > 1)
      return mdspan<T, D - 1>(q, this->strides);
    else
      return *q;
  }
};
/// \}

/// Deduction guide (needed in C++20 only).
/// \memberof mdspan
template<class T, class U, std::size_t D>
mdspan(T *, std::array<U, D>) -> mdspan<T, D>;

/// \addtogroup ranges
/// \{

/// \cond core

/// A very simple emulation of std::ranges::iota_view from C++20.
/// \gpu.
template<class I>
struct iota_view {
  static_assert(!std::is_const_v<I>, "integer type must not be qualified");
  struct iterator {
    using value_type = I;
    using reference = I;
    using pointer = void;
    using difference_type = I;
    using iterator_category = std::input_iterator_tag;

    KOKKOS_INLINE_FUNCTION constexpr iterator(I i = I()) : i(i) {}

    KOKKOS_INLINE_FUNCTION constexpr I operator*() const {
      return i;
    }
    KOKKOS_INLINE_FUNCTION constexpr I operator[](difference_type n) {
      return i + n;
    }

    KOKKOS_INLINE_FUNCTION constexpr iterator & operator++() {
      ++i;
      return *this;
    }
    [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr iterator operator++(int) {
      const iterator ret = *this;
      ++*this;
      return ret;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator & operator--() {
      --i;
      return *this;
    }
    [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr iterator operator--(int) {
      const iterator ret = *this;
      --*this;
      return ret;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator & operator+=(difference_type n) {
      i += n;
      return *this;
    }
    KOKKOS_INLINE_FUNCTION friend constexpr iterator
    operator+(difference_type n, iterator i) {
      i += n;
      return i;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator operator+(
      difference_type n) const {
      return n + *this;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator & operator-=(difference_type n) {
      i -= n;
      return *this;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator operator-(
      difference_type n) const {
      iterator ret = *this;
      ret -= n;
      return ret;
    }
    KOKKOS_INLINE_FUNCTION constexpr difference_type operator-(
      const iterator & r) const {
      return i - r.i;
    }

    KOKKOS_INLINE_FUNCTION constexpr bool operator==(
      const iterator & r) const noexcept {
      return i == r.i;
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator!=(
      const iterator & r) const noexcept {
      return !(*this == r);
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator<(
      const iterator & r) const noexcept {
      return i < r.i;
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator>(
      const iterator & r) const noexcept {
      return r < *this;
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator<=(
      const iterator & r) const noexcept {
      return !(*this > r);
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator>=(
      const iterator & r) const noexcept {
      return !(*this < r);
    }

  private:
    I i;
  };

  iota_view() = default;
  constexpr iota_view(I b, I e) : b(b), e(e) {}
  KOKKOS_INLINE_FUNCTION constexpr iterator begin() const noexcept {
    return b;
  }
  KOKKOS_INLINE_FUNCTION constexpr iterator end() const noexcept {
    return e;
  }
  KOKKOS_INLINE_FUNCTION constexpr bool empty() const {
    return b == e;
  }

  KOKKOS_INLINE_FUNCTION constexpr explicit operator bool() const {
    return !empty();
  }

  KOKKOS_INLINE_FUNCTION constexpr auto size() const {
    return e - b;
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) front() const {
    return *begin();
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) back() const {
    return *--end();
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) operator[](I i) const {
    return begin()[i];
  }

private:
  iterator b, e;
};

// A generic iterator implementation in terms of subscripting.
template<class C>
struct index_iterator {
private:
  C * c;
  std::size_t i;

public:
  using reference = decltype((*c)[i]);
  using value_type = std::remove_reference_t<reference>;
  using pointer =
    std::conditional_t<std::is_reference_v<reference>, value_type *, void>;
  using difference_type = std::ptrdiff_t;
  using iterator_category = std::random_access_iterator_tag;

  KOKKOS_INLINE_FUNCTION index_iterator() noexcept
    : index_iterator(nullptr, 0) {}
  KOKKOS_INLINE_FUNCTION index_iterator(C * p, std::size_t i) : c(p), i(i) {}

  KOKKOS_INLINE_FUNCTION decltype(auto) operator*() const {
    return (*this)[0];
  }
  KOKKOS_INLINE_FUNCTION auto operator->() const {
    return &**this;
  }

  KOKKOS_INLINE_FUNCTION decltype(auto) operator[](difference_type n) const {
    return (*c)[i + n];
  }

  KOKKOS_INLINE_FUNCTION index_iterator & operator++() {
    ++i;
    return *this;
  }
  [[nodiscard]] KOKKOS_INLINE_FUNCTION index_iterator operator++(int) {
    index_iterator ret = *this;
    ++*this;
    return ret;
  }
  KOKKOS_INLINE_FUNCTION index_iterator & operator--() {
    --i;
    return *this;
  }
  [[nodiscard]] KOKKOS_INLINE_FUNCTION index_iterator operator--(int) {
    index_iterator ret = *this;
    --*this;
    return ret;
  }

  KOKKOS_INLINE_FUNCTION index_iterator & operator+=(difference_type n) {
    i += n;
    return *this;
  }
  KOKKOS_INLINE_FUNCTION friend index_iterator operator+(difference_type n,
    index_iterator i) {
    return i += n;
  }
  KOKKOS_INLINE_FUNCTION index_iterator operator+(difference_type n) const {
    return n + *this;
  }
  KOKKOS_INLINE_FUNCTION index_iterator & operator-=(difference_type n) {
    i -= n;
    return *this;
  }
  KOKKOS_INLINE_FUNCTION friend index_iterator operator-(difference_type n,
    index_iterator i) {
    return i -= n;
  }
  KOKKOS_INLINE_FUNCTION index_iterator operator-(difference_type n) const {
    return n - *this;
  }
  KOKKOS_INLINE_FUNCTION difference_type operator-(
    const index_iterator & o) const {
    return i - o.i;
  }

  KOKKOS_INLINE_FUNCTION bool operator==(const index_iterator & o) const {
    return i == o.i;
  }
  KOKKOS_INLINE_FUNCTION bool operator!=(const index_iterator & o) const {
    return i != o.i;
  }
  KOKKOS_INLINE_FUNCTION bool operator<(const index_iterator & o) const {
    return i < o.i;
  }
  KOKKOS_INLINE_FUNCTION bool operator<=(const index_iterator & o) const {
    return i <= o.i;
  }
  KOKKOS_INLINE_FUNCTION bool operator>(const index_iterator & o) const {
    return i > o.i;
  }
  KOKKOS_INLINE_FUNCTION bool operator>=(const index_iterator & o) const {
    return i >= o.i;
  }

  std::size_t index() const noexcept {
    return i;
  }
};

template<class D> // CRTP, but D might be const
struct with_index_iterator {
  using iterator = index_iterator<D>;

  KOKKOS_INLINE_FUNCTION iterator begin() const noexcept {
    return {derived(), 0};
  }

  KOKKOS_INLINE_FUNCTION iterator end() const noexcept {
    const auto * p = derived();
    return {p, p->size()};
  }

private:
  KOKKOS_INLINE_FUNCTION D * derived() const noexcept {
    return static_cast<D *>(this);
  }
};

/// A very simple emulation of std::ranges::transform_view from C++20.
/// \gpu.
template<class C, class F>
struct transform_view {
private:
  C c;
  F f;

public:
  template<bool Const>
  struct iterator {
  private:
    using base_iterator = decltype(std::begin(
      std::declval<std::conditional_t<Const, const C, C> &>()));
    using traits = std::iterator_traits<base_iterator>;

  public:
    using difference_type = typename traits::difference_type;
    using reference = decltype(std::declval<const F &>()(
      std::declval<typename traits::reference>()));
    using value_type = std::remove_cvref_t<reference>;
    using pointer = void;
    using iterator_category = std::conditional_t<std::is_reference_v<reference>,
      typename traits::iterator_category,
      std::input_iterator_tag>;

    constexpr iterator() noexcept
      : iterator({}, nullptr) {} // null F won't be used
    constexpr iterator(base_iterator p, const F * f) noexcept : p(p), f(f) {}

    KOKKOS_INLINE_FUNCTION constexpr iterator & operator++() {
      ++p;
      return *this;
    }
    [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr iterator operator++(int) {
      const iterator ret = *this;
      ++*this;
      return ret;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator & operator--() {
      --p;
      return *this;
    }
    [[nodiscard]] KOKKOS_INLINE_FUNCTION constexpr iterator operator--(int) {
      const iterator ret = *this;
      --*this;
      return ret;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator & operator+=(difference_type n) {
      p += n;
      return *this;
    }
    KOKKOS_INLINE_FUNCTION friend constexpr iterator
    operator+(difference_type n, iterator i) {
      i += n;
      return i;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator operator+(
      difference_type n) const {
      return n + *this;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator & operator-=(difference_type n) {
      p -= n;
      return *this;
    }
    KOKKOS_INLINE_FUNCTION constexpr iterator operator-(
      difference_type n) const {
      iterator ret = *this;
      ret -= n;
      return ret;
    }
    KOKKOS_INLINE_FUNCTION constexpr difference_type operator-(
      const iterator & i) const {
      return p - i.p;
    }

    KOKKOS_INLINE_FUNCTION constexpr bool operator==(
      const iterator & i) const noexcept {
      return p == i.p;
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator!=(
      const iterator & i) const noexcept {
      return !(*this == i);
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator<(
      const iterator & i) const noexcept {
      return p < i.p;
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator>(
      const iterator & i) const noexcept {
      return i < *this;
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator<=(
      const iterator & i) const noexcept {
      return !(*this > i);
    }
    KOKKOS_INLINE_FUNCTION constexpr bool operator>=(
      const iterator & i) const noexcept {
      return !(*this < i);
    }

    KOKKOS_INLINE_FUNCTION constexpr reference operator*() const {
      return std::invoke(*f, *p);
    }
    // operator-> makes sense only for a true 'reference'
    KOKKOS_INLINE_FUNCTION constexpr reference operator[](
      difference_type n) const {
      return *(*this + n);
    }

  private:
    base_iterator p;
    const F * f;
  }; // struct iterator

  /// Wrap a container.
  constexpr transform_view(C c, F f = {})
    : c(std::forward<C>(c)), f(std::move(f)) {}

  KOKKOS_INLINE_FUNCTION constexpr iterator<false> begin() noexcept {
    return {std::begin(c), &f};
  }
  KOKKOS_INLINE_FUNCTION constexpr iterator<true> begin() const noexcept {
    return {std::begin(c), &f};
  }
  KOKKOS_INLINE_FUNCTION constexpr iterator<false> end() noexcept {
    return {std::end(c), &f};
  }
  KOKKOS_INLINE_FUNCTION constexpr iterator<true> end() const noexcept {
    return {std::end(c), &f};
  }

  KOKKOS_INLINE_FUNCTION constexpr bool empty() const {
    return std::begin(c) == std::end(c);
  }
  KOKKOS_INLINE_FUNCTION constexpr explicit operator bool() const {
    return !empty();
  }

  KOKKOS_INLINE_FUNCTION constexpr auto size() const {
    return std::distance(std::begin(c), std::end(c));
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) front() {
    return *begin();
  }
  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) front() const {
    return *begin();
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) back() {
    return *--end();
  }
  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) back() const {
    return *--end();
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) operator[](
    typename iterator<false>::difference_type i) {
    return begin()[i];
  }
  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) operator[](
    typename iterator<true>::difference_type i) const {
    return begin()[i];
  }

}; // struct transform_view

/// A simple emulation of \c std::stride_view from C++23 for random-access
/// underlying ranges.
/// \param o initial offset (not part of C++23)
template<class R>
constexpr auto
stride_view(R && r,
  typename std::iterator_traits<decltype(std::begin(
    std::declval<R>()))>::difference_type n,
  decltype(n) o = 0) {
  using I = std::make_unsigned_t<decltype(n)>;
  const I sz = ceil_div<I>(std::size(r) - o, n); // before moving
  return transform_view(
    iota_view<I>(0, sz), [r = std::forward<R>(r), n, o](I i) -> decltype(auto) {
      return r[i * n + o];
    });
}

/// \endcond

/// A view of part of a range.  Analogous to a combination of
/// \c std::take_view and \c std::drop_view from C++20.
///
/// \gpu.
template<class R>
struct substring_view {
  using iterator = decltype(std::begin(std::declval<R>()));
  using difference_type =
    typename std::iterator_traits<iterator>::difference_type;

  /// Select a substring of a range.
  /// \param r input (stored in this object)
  /// \param i starting index
  /// \param n number of elements (must be in bounds)
  constexpr substring_view(R r, difference_type i, difference_type n)
    : alive(std::move(r)), b(std::next(std::begin(alive), i)), n(n) {}

  KOKKOS_INLINE_FUNCTION constexpr iterator begin() const {
    return b;
  }
  KOKKOS_INLINE_FUNCTION constexpr iterator end() const {
    return std::next(b, n);
  }

  KOKKOS_INLINE_FUNCTION constexpr bool empty() const {
    return !n;
  }
  KOKKOS_INLINE_FUNCTION constexpr explicit operator bool() const {
    return n;
  }

  KOKKOS_INLINE_FUNCTION constexpr std::make_unsigned_t<difference_type>
  size() const {
    return n;
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) front() const {
    return *b;
  }
  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) back() const {
    return b[n - 1];
  }

  KOKKOS_INLINE_FUNCTION constexpr decltype(auto) operator[](
    difference_type i) const {
    return b[i];
  }

private:
  R alive;
  iterator b;
  difference_type n;
};

/// A simple subset of \c std::ranges::transform from C++20.
/// \gpu{function}.
/// \param s source range
/// \param d destination iterator
template<class S, class D, class F>
KOKKOS_FUNCTION constexpr void
transform(S && s, D d, F && f) {
  for(auto && x : s)
    *d = f(std::forward<decltype(x)>(x)), ++d;
}

/// A subset of \c std::ranges::partition_point from C++20.
/// \gpu{function}.
/// \param r random-access range
/// \return an iterator to the first element for which \a f returns \c false
template<class R, class F>
KOKKOS_FUNCTION constexpr auto
partition_point(R && r, F && f) {
  auto b = std::begin(r), e = std::end(r);
  while(b != e) {
    auto m = b + (e - b) / 2;
    if(f(*m))
      b = m + 1;
    else
      e = m;
  }
  return b;
}

/// Find the index of a value in a sorted range.
/// \gpu{function}.
/// \param r random-access range
template<class R,
  class T = std::remove_reference_t<decltype(*std::begin(std::declval<R>()))>>
KOKKOS_FUNCTION constexpr auto
binary_index(R && r, const T & t) {
  const auto b = std::begin(r);
  return (partition_point)(std::forward<R>(r), [&](const auto & x) {
    return x < t;
  }) - b;
}

/// A view of a (partial) permutation of a range.  Elements need not be sorted
/// (though see also \c #binary_index) and may be repeated (with caution for
/// the resulting aliasing).
///
/// \gpu{function}.
/// \param b random-access starting iterator
/// \param r range of offsets from \a b
/// \return view of selected elements, random access iff \c R is
template<class B, class R>
KOKKOS_FUNCTION constexpr auto
permutation_view(B b, R r) {
  return transform_view(std::move(r),
    [b = std::move(b)](const auto & i) -> decltype(auto) { return *(b + i); });
}

/// \cond core
/// A simple implementation of ckd_mul from C++26
/// \param result address to store the multiplication result
/// \param a unsigned integer value
/// \param b unsigned integer value
/// \return false if *result was assigned a valid multiplication result, true
/// otherwise.
template<class R, class A, class B>
bool
ckd_mul(R * result, A a, B b) {
  static_assert(
    std::is_unsigned_v<R> && std::is_unsigned_v<A> && std::is_unsigned_v<B>,
    "ckd_mul only well-defined for unsigned integers");
  *result = a * b;
  return a != 0 && b > std::numeric_limits<R>::max() / a;
}
/// \endcond

/// \}
} // namespace util
} // namespace flecsi

template<class T>
constexpr bool std::ranges::enable_borrowed_range<flecsi::util::span<T>> = true;

#endif
