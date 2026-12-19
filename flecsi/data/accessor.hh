// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_DATA_ACCESSOR_HH
#define FLECSI_DATA_ACCESSOR_HH

#include "flecsi/data/topology_accessor.hh"
#include "flecsi/exec/launch.hh"
#include "flecsi/exec/scheduler.hh"
#include "flecsi/topo/size.hh"
#include "flecsi/util/array_ref.hh"
#include <flecsi/data/field.hh>

#include <algorithm>
#include <iterator>
#include <memory>
#include <span>
#include <stack>

namespace flecsi {
namespace data {
/// \addtogroup data
/// \{

template<class>
struct multi;

namespace detail {
template<class F>
void
require_host(F && f) {
  host_only h; // lvalue required
  std::forward<F>(f)(h, [](auto &) { return nullptr; });
}

template<class F>
void
require_epilog(F && f) {
  save_for_epilog epilog_tag; // lvalue required
  std::forward<F>(f)(epilog_tag, util::identity());
}

template<Privileges P, class S, class F>
void
construct(S && s, F && f) {
  if constexpr(privilege_discard(P) &&
               !std::is_trivially_default_constructible_v<
                 std::remove_reference_t<
                   decltype(*std::declval<S>()().begin())>>) {
    require_host(std::forward<F>(f));
    auto && a = std::forward<S>(s)();
    std::uninitialized_default_construct(a.begin(), a.end());
  }
}

template<class T, layout L, Privileges P, bool Span>
void
destroy_task(typename field<T, L>::template accessor1<P> a,
  std::
    conditional_t<portable_v<T>, std::nullptr_t, exec::group::match>) noexcept {
  const auto && s = [&] {
    if constexpr(Span)
      return a.span();
    else
      return a;
  }();
  std::destroy(s.begin(), s.end());
}
template<Privileges P,
  bool Span = true,
  class T,
  layout L,
  class Topo,
  typename Topo::index_space S>
void
destroy(const field_reference<T, L, Topo, S> & r) {
  scheduler::instance->execute<destroy_task<T,
    L,
    privilege_ghost_repeat<rw, wo, privilege_count(P)>,
    Span>>(r, [] {
    if constexpr(portable_v<T>)
      return nullptr;
    else
      // With general groups, we'll want to record which group owns the field.
      return exec::group::world();
  }());
}
template<class T, Privileges P>
using element_t = util::maybe_const<!privilege_write(P), T>;

struct Bool {
  Bool(bool b = false) noexcept : b(b) {}
  operator bool &() noexcept {
    return b;
  }
  operator const bool &() const noexcept {
    return b;
  }

  template<class T>
  using maybe = std::conditional_t<std::is_same_v<T, bool>, Bool, T>;

private:
  bool b;
};

template<class T, Privileges P, bool M>
using particle_raw =
  typename field<T, data::particle>::base_type::template accessor1<
    !M && get_privilege(0, P) == wo ? privilege_pack<rw> : P>;
} // namespace detail

// All accessors are ultimately implemented in terms of those for the raw
// layout, minimizing the amount of backend-specific code required.

/// Accessor for a single value.  \gpu.
template<typename DATA_TYPE, Privileges PRIVILEGES>
struct accessor<single, DATA_TYPE, PRIVILEGES> : send_tag {
  using value_type = DATA_TYPE;
  // We don't actually inherit from base_type; we don't want its interface.
  using base_type = accessor<dense, DATA_TYPE, PRIVILEGES>;
  using element_type = typename base_type::element_type;

  /// Get the value.
  KOKKOS_INLINE_FUNCTION element_type & get() const {
    return base(0);
  } // data
  /// Convert to the value.
  KOKKOS_INLINE_FUNCTION operator element_type &() const {
    return get();
  } // value

  /// Assign to the value.
  KOKKOS_INLINE_FUNCTION const accessor & operator=(
    const DATA_TYPE & value) const {
    return const_cast<accessor &>(*this) = value;
  } // operator=
  /// Assign to the value.
  KOKKOS_INLINE_FUNCTION accessor & operator=(const DATA_TYPE & value) {
    get() = value;
    return *this;
  } // operator=

  /// Get the value.
  KOKKOS_INLINE_FUNCTION element_type & operator*() const {
    return get();
  }
  /// Access a member of the value.
  KOKKOS_INLINE_FUNCTION element_type * operator->() const {
    return &get();
  } // operator->

  base_type & get_base() {
    return base;
  }
  const base_type & get_base() const {
    return base;
  }
  template<class F>
  void send(F && f) {
    std::forward<F>(f)(
      get_base(), [](const auto & r) { return r.template cast<dense>(); });
  }

  // can be null in a multi object:
  KOKKOS_INLINE_FUNCTION element_type * data() const {
    return get_base().get_base().span().data();
  }

private:
  base_type base;
}; // struct accessor

/// Accessor for computing reductions.  \gpu.
/// Name via \c field::reduction.
/// Usable only with the global topology.  Pass a normal \c field_reference.
/// The previous field value contributes to the result.
/// \tparam R \ref fold "reduction operation"
/// \tparam T data type
template<class R, typename T>
struct reduction_accessor : bind_tag {
  using element_type = T;
  using size_type = typename std::span<element_type>::size_type;

  /// Prepare to update en element.
  /// \return a callable that merges its \p T argument into the field element
  KOKKOS_INLINE_FUNCTION auto operator[](size_type index) const {
    return [&v = s[index]](const T & r) { v = R::combine(v, r); };
  }

  void bind(std::span<element_type> x) { // for bind_accessors
    s = x;
  }

  /// Access the underlying elements.
  KOKKOS_INLINE_FUNCTION util::span<element_type> span() const {
    return s;
  }

private:
  std::span<element_type> s;
};

/// Accessor for potentially uninitialized memory.
/// \gpu.
template<typename DATA_TYPE, Privileges PRIVILEGES>
struct accessor<raw, DATA_TYPE, PRIVILEGES> : bind_tag {
  using value_type = DATA_TYPE;
  using element_type = detail::element_t<DATA_TYPE, PRIVILEGES>;

  /// Get the allocated memory.
  KOKKOS_INLINE_FUNCTION util::span<element_type> span() const {
    return s;
  }

  void bind(std::span<element_type> x) { // for bind_accessors
    s = x;
  }

private:
  std::span<element_type> s;
}; // struct accessor

/// Accessor for ordinary fields.
/// \gpu.
/// \see \link accessor<raw,DATA_TYPE,PRIVILEGES> the base class\endlink
template<class T, Privileges P>
struct accessor<dense, T, P> : accessor<raw, T, P>, send_tag {
  using base_type = accessor<raw, T, P>;
  using size_type = typename decltype(base_type().span())::size_type;

  /// Index with bounds checking (except with \c NDEBUG).
  KOKKOS_INLINE_FUNCTION typename accessor::element_type & operator()(
    size_type index) const {
    const auto s = this->span();
    assert(index < s.size() && "index out of range");
    return s[index];
  } // operator()

  /// Index without bounds checking (even without \c NDEBUG).
  KOKKOS_INLINE_FUNCTION typename accessor::element_type & operator[](
    size_type index) const {
    return this->span()[index];
  }

  base_type & get_base() {
    return *this;
  }
  const base_type & get_base() const {
    return *this;
  }
  template<class F>
  void send(F && f) {
    std::forward<F>(f)(get_base(), [](const auto & r) {
      // TODO: use just one task for all fields
      if constexpr(privilege_discard(P) && !std::is_trivially_destructible_v<T>)
        r.cleanup([r] { detail::destroy<P>(r); });
      return r.template cast<raw>();
    });
    detail::construct<P>([this] { return this->span(); }, std::forward<F>(f));
  }
};

// The offsets privileges are separate because they are writable for mutators
// but read-only for even writable accessors.

/// Accessor for ragged fields.  \gpu.
/// \tparam P if write-only, rows do not change size but their elements are
///   reinitialized
/// \if core
/// \tparam OP for offsets
/// \endif
/// \see \link accessor<raw,DATA_TYPE,PRIVILEGES> the base class\endlink
template<class T, Privileges P, Privileges OP>
struct ragged_accessor
  : accessor<raw, T, privilege_pack<privilege_merge(P)>>,
    send_tag,
    util::with_index_iterator<const ragged_accessor<T, P, OP>> {
  using base_type = typename ragged_accessor::accessor;
  using typename base_type::element_type;
  using Offsets = typename field<T, ragged>::Offsets::template accessor1<OP>;
  using Offset = typename Offsets::value_type;
  using size_type = typename Offsets::size_type;
  using row = util::span<element_type>;
  using vector = util::vector_ref<T>; // only for writable offsets

  /// Get the row at an index point.
  /// \return \c util::span
  KOKKOS_INLINE_FUNCTION row operator[](size_type i) const {
    const auto [b, n] = off(i);
    return get_base().span().subspan(b).first(n);
  }
  /// Return the number of rows.
  KOKKOS_INLINE_FUNCTION size_type size() const noexcept {
    return off.span().size();
  }
  /// Return the number of elements across all rows.
  /// \warning Do not call if the rows have been unpacked by \c
  ///   mutator::reserve.
  /// \deprecated Sum row sizes if needed: noncontiguous storage will not
  ///   keep this value up to date.
  [[deprecated("sum row sizes")]] KOKKOS_INLINE_FUNCTION util::id
  total() const noexcept {
    const auto s = off.span();
    if(s.empty())
      return 0;
    const Offset & o = s.back();
    return o.start + o.size;
  }

  /// Get the elements without any row structure.
  /// \warning Do not call if the rows have been unpacked by \c
  ///   mutator::reserve.
  /// \deprecated Use (the non-contiguous) \c std::ranges::join_view.
  [[deprecated("use std::ranges::join_view")]]
  KOKKOS_INLINE_FUNCTION util::span<element_type> span() const {
    return get_base().span().first(total());
  }

  base_type & get_base() {
    return *this;
  }
  KOKKOS_INLINE_FUNCTION const base_type & get_base() const {
    return *this;
  }

  Offsets & get_offsets() {
    return off;
  }
  KOKKOS_INLINE_FUNCTION const Offsets & get_offsets() const {
    return off;
  }
  template<class F>
  void send(F && f) {
    f(get_base(), [](const auto & r) {
      const field_id_t i = r.fid();
      // The dirty flag on the ordinary associated region is used (in a
      // trivial sense) for the offsets that are never copied directly.  Use
      // the flag on the ragged-elements region for the actual ghost copy:
      auto & t = r.get_elements();
      if constexpr(privilege_count(P) > 1) {
        region & reg = t.template get_region<topo::elements>();
        [[maybe_unused]] const copy_plan * const cp =
          reg.ghost_copy<P>(*scheduler::instance, r);
        flog_assert(!cp, "copy_plan selected for ragged field");
        reg.ghost<P>(i); // restore any dirty flag cleared by the copy itself
      }
      if constexpr(privilege_discard(P) && !std::is_trivially_destructible_v<T>)
        r.cleanup([r] { detail::destroy<P>(r); });
      // Resize after the ghost copy (which can add elements and can perform
      // its own resize) rather than in the mutator before getting here:
      if constexpr(privilege_write(OP))
        if(!exec::is_tracing())
          t.maybe_resize();
      return field_reference<T,
        raw,
        topo::policy_t<std::remove_reference_t<decltype(t)>>,
        topo::elements>(i, t);
    });
    std::forward<F>(f)(get_offsets(),
      [](const auto & r) { return r.template cast<dense, Offset>(); });
    // These do nothing on the caller side:
    if constexpr(privilege_discard(OP)) {
      const auto s = off.span();
      std::fill(s.begin(), s.end(), Offset());
    }
    else
      detail::construct<P>(
        [this] { return std::views::join(*this); }, std::forward<F>(f));
  }

  KOKKOS_INLINE_FUNCTION vector vec(size_type i) const {
    auto & [b, n] = off[i];
    std::span<T> s = get_base().span();
    if(i < off.span().size() - 1)
      s = s.first(off[i + 1].start);
    return {s.subspan(b), n};
  }

private:
  Offsets off;
};

template<class T, Privileges P>
struct accessor<ragged, T, P>
  : ragged_accessor<T, P, privilege_repeat<ro, privilege_count(P)>> {};

/// Mutator for ragged fields.
/// Sizes are \ref topo::repartition::resize "applied" before launching the
/// task.  New sizes are \ref topo::with_size::growth "chosen" for the next
/// task based on usage except in a GPU task (or when \c reserve is used).
/// This automatic resizing is \b deprecated.
/// \tparam P if write-only, all rows are discarded
template<class T, Privileges P>
struct mutator<ragged, T, P>
  : send_tag, util::with_index_iterator<const mutator<ragged, T, P>> {
  static_assert(std::is_nothrow_move_constructible_v<T>,
    "the data type should not throw from a move constructor.");
  static_assert(std::is_nothrow_move_assignable_v<T>,
    "the data type should not throw from a move assignment.");
  static_assert(std::is_nothrow_destructible_v<T>,
    "the data type should not throw from a destructor.");
  static_assert(privilege_write(P), "mutators cannot be read-only");

  using base_type = ragged_accessor<T,
    P,
    privilege_repeat<privilege_discard(P) ? wo : rw, privilege_count(P)>>;
  using size_type = typename base_type::size_type;

private:
  using Overflow = std::vector<detail::Bool::maybe<T>>;
  using TaskBuffer = std::vector<Overflow>;

  using base_row = typename base_type::row;
  using span_iterator = typename base_row::iterator; // T*
  using buffer_iterator = typename std::vector<T>::iterator;

public:
  /// A row handle.
  /// \note In a GPU task or when \c mutator::reserve has been used, the
  ///   behavior of exceeding the \c capacity() established then is undefined.
  ///   It is \b deprecated that rows automatically allocate memory otherwise.
  /// \warning Unlike for \c std::vector, there is no guarantee of contiguity
  ///   between memory locations.
  struct row : util::with_index_iterator<const row> {
    using value_type = T;
    using size_type = mutator::size_type;
    using difference_type = typename base_row::difference_type;
    using typename row::with_index_iterator::iterator;

    KOKKOS_INLINE_FUNCTION row(base_type::vector v, Overflow * o)
      : vec(v), overflow(o) {}

    /// \name std::vector operations
    /// \{

    /// <a></a>
    KOKKOS_INLINE_FUNCTION void assign(size_type count, const T & value) const {
      clear();
      resize(count, value);
    }

    template<class I, class = std::enable_if_t<!std::is_integral_v<I>>>
    KOKKOS_INLINE_FUNCTION void assign(I first, I last) const {
      clear();
      insert(this->begin(), first, last);
    }

    KOKKOS_INLINE_FUNCTION void assign(std::initializer_list<T> ilist) const {
      assign(ilist.begin(), ilist.end());
    }

    KOKKOS_INLINE_FUNCTION T & operator[](size_type i) const noexcept {
      assert(i < size() && "index out of range");
#ifndef FLECSI_DEVICE_CODE
      const auto n = vec.size();
      if(i >= n)
        return (*overflow)[i - n];
#endif
      return vec[i];
    }
    KOKKOS_INLINE_FUNCTION T & front() const noexcept {
      assert(size() > 0 && "cannot access the front of an empty row");
      return *this->begin();
    }

    KOKKOS_INLINE_FUNCTION T & back() const noexcept {
      assert(size() > 0 && "cannot access the back of an empty row");
      return this->end()[-1];
    }

    KOKKOS_INLINE_FUNCTION size_type size() const noexcept {
      return vec.size() + over_then<over_size>();
    }
    [[nodiscard]] KOKKOS_INLINE_FUNCTION bool empty() const noexcept {
      return this->size() == 0;
    }

    KOKKOS_INLINE_FUNCTION size_type max_size() const noexcept {
      return over_then<over_max>(capacity());
    }

    KOKKOS_INLINE_FUNCTION size_type capacity() const noexcept {
      return vec.capacity() + over_then<over_cap>();
    }

    /// \deprecated Use \c mutator::reserve.
    [[deprecated("use mutator::reserve")]]
    KOKKOS_INLINE_FUNCTION void reserve(size_type n) const {
      if(n > vec.capacity()) {
#ifdef FLECSI_DEVICE_CODE
        assert(false);
#else
        overflow->reserve(n - vec.capacity());
#endif
      }
    }

    /// \deprecated Do nothing (when using \c mutator::reserve).
    [[deprecated("use mutator::reserve and omit call")]]
    KOKKOS_INLINE_FUNCTION void shrink_to_fit() const {
      vec.shrink_to_fit(); // no-op
#ifndef FLECSI_DEVICE_CODE
      if(overflow)
        overflow->shrink_to_fit();
#endif
    }

    KOKKOS_INLINE_FUNCTION void clear() const noexcept {
      erase(this->begin(), this->end());
    }

    KOKKOS_INLINE_FUNCTION iterator insert(iterator pos,
      const T & value) const {
      return emplace(pos, value);
    }

    KOKKOS_INLINE_FUNCTION iterator insert(iterator pos, T && value) const {
      return emplace(pos, std::move(value));
    }

    KOKKOS_INLINE_FUNCTION iterator insert(iterator pos,
      size_type count,
      const T & value) const {
      assert(pos <= this->end() && "cannot insert beyond end of the row");
      auto const middle = this->end();
      { // scope to unwind push_back calls if we fail partway through
        auto guard = get_exception_guard();
        size_type const scount =
          std::min<size_type>(count, vec.capacity() - vec.size());
        size_type const bcount = count - scount;
        vec.insert(vec.end(), scount, value);
        if(bcount)
#ifdef FLECSI_DEVICE_CODE
          assert(false);
#else
          overflow->insert(overflow->end(), bcount, value);
#endif
        guard.reset = false;
      } // end of unwinding scope
      std::rotate(pos, middle, this->end());
      return pos;
    }

    template<class I, class = std::enable_if_t<!std::is_integral_v<I>>>
    KOKKOS_INLINE_FUNCTION iterator insert(iterator pos,
      I first,
      I last) const {
      assert(pos <= this->end() && "cannot insert beyond end of the row");
      auto const middle = this->end();
      { // scope to unwind push_back calls if we fail partway through
        auto guard = get_exception_guard();
        for(; first != last && vec.size() < vec.capacity(); ++first)
          vec.push_back(*first);
        if(first != last)
#ifdef FLECSI_DEVICE_CODE
          assert(false);
#else
          overflow->insert(overflow->end(), first, last);
#endif
        guard.reset = false;
      } // end of unwinding scope
      std::rotate(pos, middle, this->end());
      return pos;
    }

    KOKKOS_INLINE_FUNCTION iterator insert(iterator pos,
      std::initializer_list<T> ilist) const {
      return insert(pos, ilist.begin(), ilist.end());
    }

    template<class... AA>
    KOKKOS_INLINE_FUNCTION iterator emplace(iterator pos, AA &&... aa) const {
      assert(pos <= this->end() && "cannot insert beyond end of the row");
      auto const middle = this->end();
      emplace_back(std::forward<AA>(aa)...);
      std::rotate(pos, middle, this->end());
      return pos;
    }

    KOKKOS_INLINE_FUNCTION iterator erase(iterator pos) const noexcept {
      return erase(pos, pos + 1);
    }

    KOKKOS_INLINE_FUNCTION iterator erase(iterator first,
      iterator last) const noexcept {
      assert(first <= last && "range reversed");
      assert(
        last.index() <= size() && "cannot erase beyond the end of the row");
      if(!overflow)
        vec.erase(span_iter(first), span_iter(last));
#ifndef FLECSI_DEVICE_CODE
      else if(first.index() >= vec.capacity()) {
        // entirely in buffer
        overflow->erase(buffer_iter(first), buffer_iter(last));
      }
      else if(first != last) { // first std::move would fail
        bool const erase_buffer = last.index() >= vec.capacity();
        auto const sfirst = span_iter(first);
        auto const slast = erase_buffer ? vec.end() : span_iter(last);
        size_type const span_erase_count = slast - sfirst;
        auto const new_end = vec.end() - span_erase_count;
        auto const transfer_first =
          erase_buffer ? buffer_iter(last) : overflow->begin();
        size_type const transfer_count = std::min<size_type>(
          span_erase_count, overflow->end() - transfer_first);
        auto const transfer_last = transfer_first + transfer_count;
        std::move(slast, vec.end(), sfirst);
        std::move(transfer_first, transfer_last, new_end);
        vec.erase(new_end + transfer_count, vec.end());
        overflow->erase(overflow->begin(), transfer_last);
      }
#endif
      return first;
    }

    KOKKOS_INLINE_FUNCTION void push_back(const T & t) const {
      emplace_back(t);
    }

    KOKKOS_INLINE_FUNCTION void push_back(T && t) const {
      emplace_back(std::move(t));
    }

    template<class... AA>
    KOKKOS_INLINE_FUNCTION T & emplace_back(AA &&... aa) const {
      const auto f = [&](auto & x) -> T & {
        return x.emplace_back(std::forward<AA>(aa)...);
      };
      return
#ifndef FLECSI_DEVICE_CODE
        vec.size() >= vec.capacity() ? f(*overflow) :
#endif
                                     f(vec);
    }

    KOKKOS_INLINE_FUNCTION void pop_back() const noexcept {
      erase(this->end() - 1);
    }

    KOKKOS_INLINE_FUNCTION void resize(size_type count) const {
      resize_(count);
    }

    KOKKOS_INLINE_FUNCTION void resize(size_type count, const T & value) const {
      resize_(count, value);
    }
    /// \}

    // No swap: it would swap the handles, not the contents

  private:
    // Allows us to unwind any appends if an exception occurs, without using
    // try/catch blocks (which aren't allowed on GPUs).
    struct exception_guard {
      const row & r;
      size_type initial_size;
      bool reset{true};
      ~exception_guard() {
        if(reset) {
          r.resize(initial_size);
        }
      }
    };

    KOKKOS_INLINE_FUNCTION auto get_exception_guard() const {
      return exception_guard{*this, size()};
    }

    /// Translates a row::iterator to a span iterator.  Changes the type from
    /// row::iterator to the iterator type expected by the span.
    KOKKOS_INLINE_FUNCTION auto span_iter(iterator iter) const noexcept {
      assert(iter.index() <= vec.capacity());
      return vec.begin() + iter.index();
    }

    /// Translates a row::iterator to a buffer iterator.  Changes the type from
    /// row::iterator to the iterator type expected by the buffer, and shifts
    /// by vec.capacity() to account for the fact that some elements are in the
    /// span instead of the buffer.
    auto buffer_iter(iterator iter) const noexcept {
      assert(iter.index() >= vec.capacity());
      return overflow->begin() + (iter.index() - vec.capacity());
    }

    // We know this is only ever called with no arguments or `T const &`
    template<class... AA>
    KOKKOS_INLINE_FUNCTION void resize_(size_type count,
      AA const &... aa) const {
      static_assert(
        sizeof...(AA) <= 1, "resize_ can take only 0 or 1 arguments");
      if(count < size()) {
        erase(this->begin() + count, this->end());
      }
      else {
        auto guard = get_exception_guard();
        count -= size();
        const size_type vadd =
          std::min<size_type>(count, vec.capacity() - vec.size());
        vec.resize(vec.size() + vadd, aa...);
#ifdef FLECSI_DEVICE_CODE
        assert(count == vadd);
#else
        overflow->resize(overflow->size() + count - vadd, aa...);
#endif
        guard.reset = false;
      }
    }

    template<size_type F(const Overflow &)>
    KOKKOS_INLINE_FUNCTION size_type over_then(size_type def = {}) const {
      return
#ifndef FLECSI_DEVICE_CODE
        overflow ? F(*overflow) :
#endif
                 def;
    }
    static size_type over_size(const Overflow & o) {
      return o.size();
    }
    static size_type over_max(const Overflow & o) {
      // C++26's std::saturating_cast:
      return std::clamp(
        o.max_size(), {}, {std::numeric_limits<util::id>::max()});
    }
    static size_type over_cap(const Overflow & o) {
      return o.capacity();
    }

  private:
    // Even if !!overflow, *overflow is empty if vec has unused capacity.
    base_type::vector vec;
    Overflow * overflow;
  }; // struct row

  explicit mutator(const topo::resize::policy & p) : grow(p) {}
  ~mutator() {
    // Avoid needing a back pointer for a custom destructor:
    if(over.use_count() == 1 && !over->empty())
      commit();
  }

  /// Get the row at an index point.
  KOKKOS_INLINE_FUNCTION row operator[](size_type i) const {
    return {acc.vec(i),
#ifndef FLECSI_DEVICE_CODE
      !over->empty() ? &(*over)[i] :
#endif
                     nullptr};
  }
  /// Get the number of rows.
  KOKKOS_INLINE_FUNCTION size_type size() const noexcept {
    return acc.size();
  }

  /// Launch kernels to move each row within the storage to allow growth.
  /// Also call <code>reserve()</code>.
  /// \param ex <code>\ref executor</code>
  /// \param dest beginning of each row (increasing, from 0),
  ///   accessible to \a ex
  /// \attention In the current implementation, this operation is very
  ///   expensive if a significant fraction of the previously free space used
  ///   follows any one row (_e.g._, the last in a packed configuration).
  /// \warning \c ragged_accessor::span and \c ragged_accessor::total must not
  ///   be used if the rows are not packed.
  void reserve(auto ex, std::span<util::id> dest) const {
    if(dest.size() != size())
      flog_fatal(dest.size() << " positions for " << size() << " rows");
    const auto iv = util::indices(size());
    auto & acc = this->acc; // shadow for capture
    ex.forall(i, iv) {
      const util::id r = acc.size();
      const auto off = acc.get_offsets().span();
      const auto p0 = acc.get_base().span().begin();
      const auto d0 = dest.begin();
      const auto invert = [&](util::id p, util::id b, util::id e) {
        const util::id i = std::upper_bound(d0 + b, d0 + e, p) - d0 - 1;
        return std::make_pair(i, p - dest[i]);
      };
      const auto v = acc.vec(i);
      assert(i || !dest[i]);
      assert(dest[i] + v.size() <=
             (i < r - 1 ? dest[i + 1] : acc.get_base().span().size()));
      util::id p = v.end() - p0, e = v.begin() + v.capacity() - p0;
      auto [di, dj] = invert(p, 0, r);
      auto doff = off.begin() + di;
      while(p < e) {
        if(dj < doff->size) { // implies the first value of f below
          util::id mi = di, m = p++, f = doff->start + dj++;
          new(&p0[m]) T(std::move(p0[f]));
          while(true) {
            m = f;
            const auto [i2, j2] = invert(m,
              m >= dest[mi] ? mi : 0,
              [&, up = mi + 1] { return up < r && m < dest[up] ? up : r; }());
            mi = i2;
            const auto [b, n] = off[i2];
            if(j2 >= n)
              break;
            f = b + j2;
            p0[m] = std::move(p0[f]);
          }
          p0[m].~T();
        }
        else if(++di == r)
          break;
        else {
          p = dest[di];
          dj = 0;
          ++doff;
        }
      }
    };
    ex.forall(i, iv) {
      acc.get_offsets()[i].start = dest[i];
    };
    reserve();
  }
  /// Disable the deprecated features of per-row allocation, packing upon task
  /// completion, and automatic resizing of element storage based on usage.
  /// Use in a non-GPU task that does not need to relocate rows to retain
  /// the layout created by doing so previously.
  /// \note The rows must not have been extended by this \c mutator.
  void reserve() const {
    for([[maybe_unused]] auto & o : *over)
      assert(o.empty());
    over->clear(); // shared with any copies
  }
  void maybe_reserve() const { // preserve any layout exploded by the user
    bool gap = false;
    for(auto r : *this) {
      if(gap) {
        reserve();
        break;
      }
      gap = r.size() < r.capacity();
    }
  }

  base_type & get_base() {
    return acc;
  }
  const base_type & get_base() const {
    return acc;
  }
  auto & get_size() {
    return sz;
  }
  const topo::resize::policy & get_grow() const {
    return grow;
  }
  template<class F>
  void send(F && f) {
    detail::require_epilog(f);
    f(get_base(), util::identity());
    std::forward<F>(f)(
      get_size(), [](const auto & r) { return r.get_elements().sizes(); });
    detail::proc_bind b{*this};
    f(b, [](auto &) { return nullptr; });
  }
  void bind(auto s) { // from the exec machinery
    const auto n = acc.get_base().span().size(); // for capture
    s.executor().forall(sr, sz.get_base().span()) {
      sr = {n, false}; // default, trivial resizing information
    };
    over = std::make_shared<TaskBuffer>(
      std::is_same_v<decltype(s), exec::gpu> ? 0 : size());
  }

private:
  /* Repack the data within the raw layout.  Shrink the storage for each row
   * that got shorter. Expand the storage for each row that got longer.
   * Rearrange data to fit into the new layout, taking care not to overwrite
   * something that's not yet been relocated.
   *
   * The total number of elements across all rows is allowed to change, but the
   * total memory required is not allowed to increase.  That is, the slack space
   * at the end of the raw layout can increase or decrease, but if you run out
   * of slack space at the end of the raw layout then the commit operation fails
   * because there's not enough memory allocated for the new layout.
   */
  void commit() const {
    const auto all = acc.get_base().span(); // the raw layout as a span
    auto & off = acc.get_offsets();
    const size_type num_rows = size();
    // Compute new endpoints
    std::vector<util::id> new_endpoints;
    new_endpoints.reserve(num_rows);
    {
      size_type end = 0;
      for(size_type irow{0}; irow < num_rows; ++irow) {
        new_endpoints.push_back(end += (*this)[irow].size());
      }
      assert(end <= all.size() &&
             "Not enough storage to commit changes for ragged mutator.");
      // Set new size for later resizing of backing storage
      sz = grow(end, all.size());
    }
    // I keep getting off-by-one errors due to the structure of the endpoints
    // arrays, so wrap them
    auto new_offsets = [&new_endpoints](size_type const irow) {
      return irow == 0 ? 0 : new_endpoints[irow - 1];
    };
    // Define row shift operations
    auto shift_row = [&all](auto const old_offset,
                       auto const num_active,
                       auto const new_offset,
                       auto left) {
      auto const shift_distance =
        left ? old_offset - new_offset : new_offset - old_offset;
      auto const min_length = std::min(shift_distance, num_active);
      auto const old_first = all.begin() + old_offset;
      auto const old_last = old_first + num_active;
      if constexpr(left) {
        auto const split = old_first + min_length;
        std::uninitialized_move(old_first, split, old_first - shift_distance);
        std::move(split, old_last, split - shift_distance);
        std::destroy(old_last - min_length, old_last);
      }
      else {
        auto const split = old_last - min_length;
        std::uninitialized_move(split, old_last, split + shift_distance);
        std::move_backward(old_first, split, old_last);
        std::destroy(old_first, old_first + min_length);
      }
    };
    // Shift the existing span data within the raw layout (neglecting buffers
    // for the moment)
    for(size_type irow{0}; irow < num_rows; /*advancement handled below*/) {
      auto const new_offset = new_offsets(irow);
      const auto old_offset = off[irow].start;
      if(new_offset == old_offset) { // This row stays put
        ++irow;
      }
      else if(new_offset < old_offset) { // This row shifts left
        shift_row(old_offset, off[irow].size, new_offset, std::true_type());
        ++irow;
      }
      else { // This row begins a shift-right block
        // Find the end of this shift-right block (may include up to last row)
        // -- A shift-left or stay-put block implies that there's enough space
        //    at the end of this block for all the shift-right operations to
        //    happen.
        size_type irow_end{irow};
        while((++irow_end < num_rows) &&
              new_offsets(irow_end) > off[irow_end].start)
          ;
        // Shift
        for(size_type j{irow_end - 1}; j >= irow; --j) {
          const auto [b, n] = off[j];
          shift_row(b, n, new_offsets(j), std::false_type());
        }
        // Advance to the next non-shift-right row
        irow = irow_end;
      }
    }
    // Store buffers
    for(size_type irow{0}; irow < num_rows; ++irow) {
      auto & overflow = (*over)[irow];
      auto & [b, n] = off[irow];
      std::uninitialized_move(overflow.begin(),
        overflow.end(),
        all.begin() + (new_endpoints[irow] - overflow.size()));
      b = new_offsets(irow);
      n += overflow.size();
      overflow.clear();
    }
  } // commit()

  base_type acc;
  topo::resize::Field::accessor<wo> sz;
  topo::resize::policy grow;
  // We must be copyable (in the empty state) to support multiple point tasks;
  // using reference semantics generally then avoids surprise.
  // Kokkos does not actually copy or destroy a functor on the device, nor
  // does it enforce trivial copyability/destructibility for a functor, so we
  // can include non-trivial members that we simply do not use on the device.
  std::shared_ptr<TaskBuffer> over;
}; // struct mutator<ragged, T, P>

// Many compilers incorrectly require the 'template' for a base class.

/// Accessor for sparse fields.  \gpu.
/// \tparam P cannot be write-only
/// \see \link ragged_accessor the base class\endlink
template<class T, Privileges P>
struct accessor<sparse, T, P>
  : field<T, sparse>::base_type::template accessor1<P>,
    util::with_index_iterator<const accessor<sparse, T, P>> {
  static_assert(!privilege_discard(P),
    "sparse accessor requires read permission");

private:
  using Field = field<T, sparse>;
  using FieldBase = typename Field::base_type;

public:
  using value_type = typename FieldBase::value_type;
  using base_type = typename FieldBase::template accessor1<P>;
  using element_type =
    std::tuple_element_t<1, typename base_type::element_type>;

private:
  using base_row = typename base_type::row;

public:
  /// A mapping backed by a row.  Use the \c ragged interface to iterate.
  struct row {
    using key_type = typename Field::key_type;
    KOKKOS_INLINE_FUNCTION row(base_row s) : s(s) {}
    /// Find an element.
    /// \param c must exist
    KOKKOS_INLINE_FUNCTION element_type & operator()(key_type c) const {
      return util::partition_point(s, [c](const value_type & v) {
        return v.first < c;
      })->second;
    }

  private:
    base_row s;
  };

  /// Get the row at an index point.
  KOKKOS_INLINE_FUNCTION row operator[](typename accessor::size_type i) const {
    return get_base()[i];
  }

  base_type & get_base() {
    return *this;
  }
  KOKKOS_INLINE_FUNCTION const base_type & get_base() const {
    return *this;
  }
  template<class F>
  void send(F && f) {
    std::forward<F>(f)(get_base(),
      [](const auto & r) { return r.template cast<ragged, value_type>(); });
  }
};

/// Mutator for sparse fields.
/// \tparam P if write-only, all rows are discarded
template<class T, Privileges P>
struct mutator<sparse, T, P>
  : send_tag, util::with_index_iterator<const mutator<sparse, T, P>> {
private:
  using Field = field<T, sparse>;

public:
  using base_type = typename Field::base_type::template mutator1<P>;
  using size_type = typename base_type::size_type;

private:
  using base_row = typename base_type::row;
  using base_iterator = typename base_row::iterator;

public:
  /// A row handle.
  /// The implementation is similar to \c std::flat_map from C++23.
  /// Insertion and deletion of elements are thus most efficient for the
  /// largest key values.
  /// \note In a GPU task or when \c mutator::reserve has been used, the
  ///   behavior of exceeding the capacity established then is undefined.
  struct row {
    using key_type = typename Field::key_type;
    using value_type = typename base_row::value_type;
    using size_type = typename base_row::size_type;

    /// Bidirectional iterator over key-value pairs.
    /// \warning Unlike \c std::map::iterator, this sort of iterator is
    ///   invalidated by insertions/deletions.
    struct iterator {
    public:
      using value_type = std::pair<const key_type &, T &>;
      using difference_type = std::ptrdiff_t;
      using reference = value_type;
      using pointer = void;
      // We could easily implement random access, but std::map doesn't.
      using iterator_category = std::bidirectional_iterator_tag;

      KOKKOS_INLINE_FUNCTION iterator(base_iterator i = {}) : i(i) {}

      /// Get an element.
      /// \return a pair of references
      KOKKOS_INLINE_FUNCTION value_type operator*() const {
        return {i->first, i->second};
      }

      KOKKOS_INLINE_FUNCTION iterator & operator++() {
        ++i;
        return *this;
      }
      KOKKOS_INLINE_FUNCTION iterator operator++(int) {
        iterator ret = *this;
        ++*this;
        return ret;
      }
      KOKKOS_INLINE_FUNCTION iterator & operator--() {
        --i;
        return *this;
      }
      KOKKOS_INLINE_FUNCTION iterator operator--(int) {
        iterator ret = *this;
        --*this;
        return ret;
      }

      KOKKOS_INLINE_FUNCTION bool operator==(const iterator & o) const {
        return i == o.i;
      }
      KOKKOS_INLINE_FUNCTION bool operator!=(const iterator & o) const {
        return i != o.i;
      }

      KOKKOS_INLINE_FUNCTION base_iterator get_base() const {
        return i;
      }

    private:
      base_iterator i;
    };

    KOKKOS_INLINE_FUNCTION row(base_row r) : r(r) {}

    /// \name std::map operations
    /// \{

    /// <a></a>
    KOKKOS_INLINE_FUNCTION T & operator[](key_type c) const {
      return try_emplace(c).first->second;
    }

    KOKKOS_INLINE_FUNCTION iterator begin() const noexcept {
      return r.begin();
    }
    KOKKOS_INLINE_FUNCTION iterator end() const noexcept {
      return r.end();
    }

    [[nodiscard]] KOKKOS_INLINE_FUNCTION bool empty() const noexcept {
      return r.empty();
    }
    KOKKOS_INLINE_FUNCTION size_type size() const noexcept {
      return r.size();
    }
    KOKKOS_INLINE_FUNCTION size_type max_size() const noexcept {
      return r.max_size();
    }

    KOKKOS_INLINE_FUNCTION void clear() const noexcept {
      r.clear();
    }
    KOKKOS_INLINE_FUNCTION std::pair<iterator, bool> insert(
      const value_type & p) const {
      auto [i, hit] = lookup(p.first);
      if(!hit)
        i = r.insert(i, p); // assignment is no-op
      return {i, !hit};
    }
    // TODO: insert(U&&), insert(value_type&&)
    template<class I>
    KOKKOS_INLINE_FUNCTION void insert(I a, I b) const {
      for(; a != b; ++a)
        insert(*a);
    }
    KOKKOS_INLINE_FUNCTION void insert(
      std::initializer_list<value_type> l) const {
      insert(l.begin(), l.end());
    }
    template<class U>
    KOKKOS_INLINE_FUNCTION std::pair<iterator, bool>
    insert_or_assign(key_type c, U && u) const {
      auto [i, hit] = lookup(c);
      if(hit)
        i->second = std::forward<U>(u);
      else
        i = r.insert(i, {c, std::forward<U>(u)}); // assignment is no-op
      return {i, !hit};
    }
    // We don't support emplace since we can't avoid moving the result.
    template<class... AA>
    KOKKOS_INLINE_FUNCTION std::pair<iterator, bool> try_emplace(key_type c,
      AA &&... aa) const {
      auto [i, hit] = lookup(c);
      if(!hit)
        i = r.insert(i,
          {std::piecewise_construct,
            std::make_tuple(c),
            std::forward_as_tuple(
              std::forward<AA>(aa)...)}); // assignment is no-op
      return {i, !hit};
    }

    KOKKOS_INLINE_FUNCTION iterator erase(iterator i) const {
      return r.erase(i.get_base());
    }
    KOKKOS_INLINE_FUNCTION iterator erase(iterator i, iterator j) const {
      return r.erase(i.get_base(), j.get_base());
    }
    KOKKOS_INLINE_FUNCTION size_type erase(key_type c) const {
      const auto [i, hit] = lookup(c);
      if(hit)
        r.erase(i);
      return hit;
    }
    // No swap: it would swap the handles, not the contents

    KOKKOS_INLINE_FUNCTION size_type count(key_type c) const {
      return lookup(c).second;
    }
    KOKKOS_INLINE_FUNCTION iterator find(key_type c) const {
      const auto [i, hit] = lookup(c);
      return hit ? i : end();
    }
    KOKKOS_INLINE_FUNCTION std::pair<iterator, iterator> equal_range(
      key_type c) const {
      const auto [i, hit] = lookup(c);
      return {i, i + hit};
    }
    KOKKOS_INLINE_FUNCTION iterator lower_bound(key_type c) const {
      return lower(c);
    }
    KOKKOS_INLINE_FUNCTION iterator upper_bound(key_type c) const {
      const auto [i, hit] = lookup(c);
      return i + hit;
    }
    /// \}

  private:
    KOKKOS_INLINE_FUNCTION base_iterator lower(key_type c) const {
      return std::partition_point(
        r.begin(), r.end(), [c](const value_type & v) { return v.first < c; });
    }
    KOKKOS_INLINE_FUNCTION std::pair<base_iterator, bool> lookup(
      key_type c) const {
      const auto i = lower(c);
      return {i, i != r.end() && i->first == c};
    }

    base_row r;
  };

  mutator(const base_type & b) : rag(b) {}

  /// Get the row at an index point.
  KOKKOS_INLINE_FUNCTION row operator[](size_type i) const {
    return get_base()[i];
  }
  /// Get the number of rows.
  KOKKOS_INLINE_FUNCTION size_type size() const noexcept {
    return rag.size();
  }
  /// Move rows to allow growth.
  /// \see The \c ragged mutator function.
  void reserve(auto ex, std::span<util::id> dest) const {
    rag.reserve(ex, dest);
  }
  /// Disable deprecated allocation features.
  /// \see The \c ragged mutator function.
  void reserve() const {
    rag.reserve();
  }

  base_type & get_base() {
    return rag;
  }
  KOKKOS_INLINE_FUNCTION const base_type & get_base() const {
    return rag;
  }
  template<class F>
  void send(F && f) {
    std::forward<F>(f)(get_base(), [](const auto & r) {
      return r.template cast<ragged, typename base_row::value_type>();
    });
  }

private:
  base_type rag;
};

/// Accessor for particle fields.  \gpu.
/// Provides bidirectional iterators over the existing particles.
/// \tparam P if write-only, particles are not created or destroyed but they
///   are reinitialized
template<class T, Privileges P, bool M>
struct particle_accessor : detail::particle_raw<T, P, M>, send_tag {
  static_assert(privilege_count(P) == 1, "particles cannot be ghosts");
  using base_type = detail::particle_raw<T, P, M>;
  using size_type = typename decltype(base_type().span())::size_type;
  using Particle = typename base_type::value_type;
  // Override base class aliases:
  using value_type = T;
  using element_type = detail::element_t<T, P>;

  struct iterator {
    using reference = element_type &;
    using value_type = element_type;
    using pointer = element_type *;
    using difference_type = std::ptrdiff_t;
    using iterator_category = std::bidirectional_iterator_tag;

    KOKKOS_INLINE_FUNCTION iterator() noexcept : iterator(nullptr, 0) {}
    KOKKOS_INLINE_FUNCTION iterator(const particle_accessor * a, size_type i)
      : a(a), i(i) {}

    KOKKOS_INLINE_FUNCTION reference operator*() const {
      return a->span()[i].data;
    }
    KOKKOS_INLINE_FUNCTION pointer operator->() const {
      return &**this;
    }

    KOKKOS_INLINE_FUNCTION iterator & operator++() {
      const auto s = a->span();
      if(++i != s.size())
        i += s[i].skip;
      return *this;
    }
    KOKKOS_INLINE_FUNCTION iterator operator++(int) {
      iterator ret = *this;
      ++*this;
      return ret;
    }
    KOKKOS_INLINE_FUNCTION iterator & operator--() {
      if(--i)
        i -= a->span()[i].skip;
      return *this;
    }
    KOKKOS_INLINE_FUNCTION iterator operator--(int) {
      iterator ret = *this;
      --*this;
      return ret;
    }

    KOKKOS_INLINE_FUNCTION bool operator==(const iterator & o) const {
      return i == o.i;
    }
    KOKKOS_INLINE_FUNCTION bool operator!=(const iterator & o) const {
      return i != o.i;
    }
    KOKKOS_INLINE_FUNCTION bool operator<(const iterator & o) const {
      return i < o.i;
    }
    KOKKOS_INLINE_FUNCTION bool operator<=(const iterator & o) const {
      return i <= o.i;
    }
    KOKKOS_INLINE_FUNCTION bool operator>(const iterator & o) const {
      return i > o.i;
    }
    KOKKOS_INLINE_FUNCTION bool operator>=(const iterator & o) const {
      return i >= o.i;
    }

    KOKKOS_INLINE_FUNCTION size_type location() const noexcept {
      return i;
    }

  private:
    const particle_accessor * a;
    size_type i;
  };

  /// \name std::hive operations
  /// \{

  /// <a></a>
  KOKKOS_INLINE_FUNCTION size_type size() const noexcept {
    const auto s = this->span();
    const auto n = s.size();
    const auto i = n ? s.front().skip : 0;
    return i == n ? n : s[i].free.prev;
  }
  KOKKOS_INLINE_FUNCTION size_type capacity() const noexcept {
    return this->span().size();
  }
  [[nodiscard]] KOKKOS_INLINE_FUNCTION bool empty() const noexcept {
    return !size();
  }

  KOKKOS_INLINE_FUNCTION iterator begin() const noexcept {
    const auto s = this->span();
    return {this, s.empty() || s.front().skip ? 0 : 1 + first_skip()};
  }
  KOKKOS_INLINE_FUNCTION iterator end() const noexcept {
    return {this, capacity()};
  }

  /// Implements \c std::hive::get_iterator.
  /// \c T must be standard-layout.
  KOKKOS_INLINE_FUNCTION iterator get_iterator_from_pointer(
    element_type * the_pointer) const noexcept {
    static_assert(std::is_standard_layout_v<Particle>);
    const auto * const p = reinterpret_cast<Particle *>(the_pointer);
    const auto ret = p - this->span().data();
    // Some skipfield values are unused, so this isn't reliable:
    assert(!p->skip != !ret && "field slot is empty");
    return iterator(this, ret);
  }
  /// \}

  base_type & get_base() {
    return *this;
  }
  KOKKOS_INLINE_FUNCTION const base_type & get_base() const {
    return *this;
  }

  template<class F>
  void send(F && f) {
    std::forward<F>(f)(get_base(), [](const auto & r) {
      if constexpr(privilege_discard(P) && !std::is_trivially_destructible_v<T>)
        r.cleanup([r] { detail::destroy<P, false>(r); });
      return r.template cast<raw, Particle>();
    });
  }

protected:
  KOKKOS_INLINE_FUNCTION size_type
  first_skip() const { // after special first element
    const auto s = this->span();
    return s.size() == 1 ? 0 : s[1].skip;
  }
};

template<class T, Privileges P>
struct accessor<particle, T, P> : particle_accessor<T, P, false> {
  template<class F>
  void send(F && f) {
    accessor::particle_accessor::send(std::forward<F>(f));
    detail::construct<P>(
      [this]() -> auto & { return *this; }, std::forward<F>(f));
  }
};

/// Mutator for particle fields.
/// \gpu; however, insertions and deletions are not thread-safe.
/// Iterators are invalidated only if their particle is removed.
/// \tparam P if write-only, all particles are discarded
/// \warning Unlike for \c std::hive, insertion fails beyond `capacity()`.
template<class T, Privileges P>
struct mutator<particle, T, P> : particle_accessor<T, P, true> {
  static_assert(privilege_write(P), "mutators cannot be read-only");

  using base_type = particle_accessor<T, P, true>;
  using typename base_type::iterator;
  using typename base_type::value_type;
  using Skip = typename base_type::base_type::value_type::size_type;

  // We don't support automatic resizing since we don't control the region.
  // TODO: Support manual resizing (by updating the skipfield appropriately)

  // Since, by design, the skipfield data structure requires no lookaside
  // tables, accessor could provide it instead of having this class at all.
  // However, the natural wo semantics differ between the two cases.

  /// \name std::hive operations
  /// \{

  /// <a></a>
  KOKKOS_INLINE_FUNCTION void clear() const noexcept {
    if(!std::is_trivially_destructible_v<T>)
      std::destroy(this->begin(), this->end());
    init();
  }

  KOKKOS_INLINE_FUNCTION iterator insert(const value_type & v) const {
    return emplace(v);
  }
  KOKKOS_INLINE_FUNCTION iterator insert(value_type && v) const {
    return emplace(std::move(v));
  }
  template<class... AA>
  KOKKOS_INLINE_FUNCTION iterator emplace(AA &&... aa) const {
    const auto s = this->span();
    const auto n = s.size();
    assert(n && "no particle space");
    Skip &ptr = s.front().skip, ret = ptr;
    assert(ret != n && "too many particles");
    auto * const head = &s[ret];
    const auto link = head->emplace(std::forward<AA>(aa)...);
    if(const Skip remain = ret ? std::exchange(head->skip, 0) - 1 : 0) {
      auto & h2 = s[++ptr];
      h2.skip = head[remain].skip = remain;
      back(h2.free.next = link.next, ptr);
    }
    else
      ptr = link.next;
    if(ptr != n) // update size
      s[ptr].free.prev = link.prev + 1;
    return {this, ret};
  }

  KOKKOS_INLINE_FUNCTION iterator erase(const iterator & it) const {
    const auto s = this->span();
    const auto n = s.size();
    assert(n && "no particles to erase");
    Skip & ptr = s.front().skip;
    const typename mutator::size_type i = it.location();
    auto * const rm = &s[i];

    const Skip end = i > 1 ? rm[-1].skip : 0, // adjacent empty run lengths
      beg = i && i < n - 1 ? rm[1].skip : 0;
    if(i)
      (rm - end)->skip = rm[beg].skip = beg + end + 1; // set up new run

    if(end)
      rm->reset(); // no links in middle of run
    // Update free list:
    if(beg) {
      const auto & f = rm[1].free;
      Skip & up = ptr == i + 1 ? ptr : s[f.prev].free.next;
      if(end) // remove right-hand run from list
        back(up = f.next, f.prev);
      else {
        back(f.next, --up);
        rm->reset(f.prev, f.next);
      }
    }
    else if(!end) { // new run
      Skip & up = ptr ? ptr : s.front().free.next; // keep element 0 first
      rm->reset(ptr && ptr < n ? /* size: */ s[ptr].free.prev : ptr, up);
      back(up, i);
      up = i;
    }
    --s[ptr].free.prev;

    return iterator(this, 1 + (i ? i + beg : this->first_skip()));
  }
  /// \}

  template<class F>
  void send(F && f) {
    base_type::send(std::forward<F>(f));
    if constexpr(privilege_discard(P))
      init(); // no-op on caller side
  }

private:
  KOKKOS_INLINE_FUNCTION void init() const {
    const auto s = this->span();
    std::uninitialized_default_construct(s.begin(), s.end());
    if(const typename mutator::Particle::size_type n = s.size()) {
      auto & a = s.front();
      a.free = {0, 1};
      a.skip = 0;
      if(n > 1) {
        auto & b = s[1];
        b.free = {0, n};
        b.skip = s.back().skip = n - 1;
      }
    }
  }

  KOKKOS_INLINE_FUNCTION void back(Skip next, Skip prev) const {
    const auto s = this->span();
    if(next < s.size())
      s[next].free.prev = prev;
  }
};

namespace detail {
template<class T>
struct scalar_access : send_tag {
  using value_type = T;

  template<class Func>
  void send(Func && f) {
    typename field<T, single>::template accessor<ro> acc;
    f(acc, util::identity());
    if((device = acc.data())) {
      detail::proc_bind b{*this};
      std::forward<Func>(f)(b, [](auto &) { return nullptr; });
    }
  }

  KOKKOS_INLINE_FUNCTION const value_type * data() const {
    return device;
  }

  KOKKOS_INLINE_FUNCTION const value_type * operator->() const {
    return &**this;
  }

  KOKKOS_INLINE_FUNCTION const value_type & operator*() const {
#ifdef FLECSI_DEVICE_CODE
    return *device; // avoid race on copy
#else
    if(copier)
      std::exchange(copier, nullptr)(*this);
    return value;
#endif
  }

  void bind(auto s) { // from the exec machinery
    if constexpr(Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                   typename decltype(s.executor()
                       .kokkos())::memory_space>::accessible) {
      // For host-accessible spaces (Serial/OpenMP), copy immediately to avoid
      // racing on the mutable value member inside OpenMP parallel regions
      value = *device;
    }
    else {
      // For device-only spaces, defer copy until first access to avoid
      // unnecessary deep_copy operations
      copier = copy<decltype(s)>;
    }
  }

private:
  // This class might be replaced before we support multiple instances of a
  // Kokkos execution-space type; for simplicity, support only the default.
  template<class S>
  static void copy(const scalar_access & s) {
    s.value = S().executor().copy(s.device);
  }

  const T * device = nullptr;
  mutable void (*copier)(const scalar_access &) = nullptr;
  mutable T value{};
};
} // namespace detail

/// \cond core

/// Metadata provided with this type is made available on the host if
/// read-only even if fields are stored on a device.  Use `*sa` or `sa->` to
/// access it and `sa.data()` to get the raw pointer.
/// \tparam P produces an ordinary accessor if writable
template<class T, privilege P>
using scalar_access = std::conditional_t<P == ro,
  detail::scalar_access<T>,
  typename field<T, single>::template accessor<P>>;

/// \endcond

/// A sequence of accessors obtained from a \c launch::mapping.
/// Pass a \c multi_reference or \c mapping to a task that accepts one.
/// <!-- This gets the short name since users must
///      declare parameters with it. -->
/// \tparam A an \c accessor, \c mutator, or \c topology_accessor
///   specialization
template<class A>
struct multi : send_tag {
  multi(Color n, const A & a) : v(n, round{{}, a}) {}

  Color depth() const {
    return v.size();
  }

  /// Get the components for each color.
  /// \code for(auto [c,a] : m.components()) \endcode
  /// \return a sized random-access range of color-accessor pairs
  auto components() const {
    return util::transform_view(
      std::span(v), [](const round & r) -> std::pair<Color, const A &> {
        return {r.row, r.a};
      });
  }
  // Usable on caller side:
  auto accessors() {
    return xform(v);
  }
  auto accessors() const {
    return xform(v);
  }

  template<class F>
  void send(F && f) {
    Color i = 0;
    for(auto & [c, a] : v) {
      f(c, [&](auto & r) {
        // Work around GCC bug #122048:
        flog_assert(r.map().depth() == Color(this->v.size()),
          "launch map has depth " << r.map().depth() << ", not " << v.size());
        return r.map().claims(i);
      });
      f(a, [&](auto & r) -> decltype(auto) { return r.data(i); });
      ++i;
    }
    // no-op on caller side:
    v.erase(
      std::remove_if(v.begin(),
        v.end(),
        [](const round & r) { return r.row.data() && r.row == borrow::nil; }),
      v.end());
  }

private:
  struct round {
    topo::claims::Field::accessor<ro> row;
    A a;
  };
  template<class V>
  static auto xform(V & v) {
    return util::transform_view(
      std::span(v), [](auto & r) -> auto & { return r.a; });
  }

  std::vector<round> v;
};

/// \}
} // namespace data

namespace exec::detail {
template<data::layout L, class T, Privileges P>
struct task_param<data::accessor<L, T, P>> {
  template<class Topo, typename Topo::index_space S>
  static data::accessor<L, T, P> replace(
    const data::field_reference<T, L, Topo, S> &) {
    return {};
  }
};
template<data::layout L, class T, Privileges P>
struct task_param<data::mutator<L, T, P>> {
  template<class Topo, typename Topo::index_space S>
  static data::mutator<L, T, P> replace(
    const data::field_reference<T, L, Topo, S> &) {
    return {};
  }
};
template<class T, Privileges P>
struct task_param<data::mutator<data::ragged, T, P>> {
  using type = data::mutator<data::ragged, T, P>;
  template<class Topo, typename Topo::index_space S>
  static type replace(
    const data::field_reference<T, data::ragged, Topo, S> & r) {
    return type(
      r.get_elements().template get_partition<topo::elements>().growth);
  }
};
template<class T, Privileges P>
struct task_param<data::mutator<data::sparse, T, P>> {
  using type = data::mutator<data::sparse, T, P>;
  template<class Topo, typename Topo::index_space S>
  static type replace(
    const data::field_reference<T, data::sparse, Topo, S> & r) {
    return exec::replace_argument<typename type::base_type>(
      r.template cast<data::ragged,
        typename field<T, data::sparse>::base_type::value_type>());
  }
};
template<class R, typename T>
struct task_param<data::reduction_accessor<R, T>> {
  template<class Topo, typename Topo::index_space S>
  static data::reduction_accessor<R, T> replace(
    const data::field_reference<T, data::dense, Topo, S> &) {
    return {};
  }
};
template<class A>
struct task_param<data::multi<A>> {
  using type = data::multi<A>;
  template<class T, data::layout L, class Topo, typename Topo::index_space S>
  static type replace(const data::multi_reference<T, L, Topo, S> & r) {
    return mk(r);
  }
  template<class P>
  static type replace(data::launch::mapping<P> & m) {
    return mk(m);
  }

private:
  template<class T>
  static type mk(T & t) {
    return {t.map().depth(), exec::replace_argument<A>(t.data(0))};
  }
};
} // namespace exec::detail
} // namespace flecsi

#endif
