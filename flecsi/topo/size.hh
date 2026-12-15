// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

// Topology components used for storing sizes of other topologies.

#ifndef FLECSI_TOPO_SIZE_HH
#define FLECSI_TOPO_SIZE_HH

#include "flecsi/data/copy.hh"
#include "flecsi/exec/future.hh"
#include "flecsi/topo/color.hh"

#include <cmath> // pow

namespace flecsi::topo {
/// \addtogroup topology
/// \{

/// \if core
/// A subtopology for storing/updating row sizes of a partition.
/// \else
/// Types for resizing partitions.
/// \endif
struct resize : specialization<column, resize> {
  /// \link flecsi::field `field`\endlink for storing sizes of a type
  /// that is assignable from and convertible to an integer
  using Field = data::prefixes_base::Field;
  static const Field::definition<resize> field;
  /// The reference type corresponding to the field for storing sizes.
  using FieldReference = decltype(field)::Reference;

  /// A heuristic for automatically resizing a partition.
  /// Each new size is derived from the current size and amount of it used.
  /// \note Reducing the size may reduce data movement, but does not by itself
  ///   release memory.
  /// \deprecated Used only for deprecated \c with_size::growth.
  struct policy {
    policy() : policy(0, 0, 0, 1, 0, nullptr) {} // avoid deprecation

    /// Specify a policy.  The defaults always maintain the current size.
    /// The floating-point parameters control geometric reallocation.
    ///
    /// \param m the minimum size to use (default 0)
    /// \param e the minimum extra space to reserve
    /// \param l fill fraction threshold for shrinking the size
    /// \param h fill fraction threshold for increasing the size
    /// \param s hysteresis control on [0,1]: larger values reallocate more
    ///   frequently for monotonic size changes but less frequently for
    ///   oscillatory ones
    /// \warning If \a s is small, \a l is small but non-zero, and any of the
    ///   other parameters are changed from their defaults, very large
    ///   allocations can result.
    [[deprecated("use repartition::resize_with")]] policy(std::size_t m,
      std::size_t e = 0,
      float l = 0,
      float h = 1,
      float s = 0)
      : policy(m, e, l, h, s, nullptr) {}

    KOKKOS_FUNCTION data::prefixes_base::size_request operator()(util::id n,
      util::id cap) const {
      const auto slow = [this](float a, float b) {
        return std::pow(a, hyst) * std::pow(b, 1 - hyst);
      };
      static constexpr auto lim = [](float x) {
        auto y = data::logical_size;
        if(x < y)
          y = x;
        return y;
      };
      const auto div = [](util::id sz, float d) -> util::id {
        return lim(std::nearbyint((sz + .5f) / d));
      };

      util::id s;
      bool req;
      if(n > hi * cap) {
        s = div(n, slow(hi, lo));
        req = true;
      }
      else if(const auto lo_thr = lo * cap; n < lo_thr) {
        const auto d = slow(lo, hi);
        s = div(n, d);
        req = div(lo_thr, d) >= std::max(min, util::id(lo_thr) + extra);
      }
      else {
        const auto d = cap * std::sqrt(hi * lo); // if 0, base never matters
        s = lim(cap * std::pow(d ? n / d : 1, 2 * (1 - hyst)));
        req = false;
      }
      const util::id clamp = std::max(min, n + extra);
      return {std::max(s, clamp), cap < clamp || (req && s != cap)};
    }

  private:
    policy(std::size_t m,
      std::size_t e,
      float l,
      float h,
      float s,
      std::nullptr_t)
      : min(m), extra(e), lo(l), hi(h), hyst(l ? s : 1) {}

    util::id min, extra;
    float lo, hi, hyst;
  };
};
// Now that resize is complete:
inline const resize::Field::definition<resize> resize::field;

/// Size information for a partition.
struct with_size { // separate to control initialization order
  explicit with_size(scheduler & s, Color n, const resize::policy & p = {})
    : sz(s, n), growth(p), rsz_required(make_future(false)) {}
  /// Access the sizes.
  /// \return field reference for \c resize::Field
  resize::FieldReference sizes() {
    return resize::field(sz);
  }
  void set_rsz_required(bool r) {
    rsz_required = make_future(r);
  }
  resize::topology sz;
  /// Automatic growth control.
  /// \deprecated Use \c repartition::resize_with.
  resize::policy growth;
  future<bool> rsz_required;
};

/// \}
} // namespace flecsi::topo

#endif
