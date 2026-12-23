// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_DATA_BACKEND_HH
#define FLECSI_DATA_BACKEND_HH

#include <cstddef>
#include <utility>
#include <vector>

#include "flecsi/config.hh"
#include "flecsi/data/field.hh"
#include "flecsi/topo/core.hh" // single_space

namespace flecsi::data {
/// \addtogroup data
/// \{

// Use {} if unknown:
enum completeness { complete = 1, incomplete = 2 };
using size2 = std::pair<std::size_t, util::id>; // rows, columns
using subrow = std::pair<util::id, util::id>; // [begin, end)
using point = std::pair<Color, util::id>;

// The size types are independent of backend:
struct prefixes_base {
  /// Information for determining the size of a field.
  /// \ingroup data
  struct size_request {
    constexpr size_request() = default;
    /// Convertible from an integer (for assignment).
    /// \deprecated Use \c set.
    [[deprecated("use set")]]
    constexpr size_request(std::size_t sz)
      : size_request(sz, false) {}
    constexpr size_request(std::size_t sz, bool rsz_req)
      : sz(sz), hard(rsz_req) {}
    /// Convertible to an integer.
    /// \deprecated Use \c get.
    [[deprecated("use get")]] constexpr operator std::size_t() const {
      return sz;
    }
    constexpr bool required() const {
      return hard;
    }

    /// Request a size.
    constexpr void set(std::size_t n) {
      sz = n;
    }
    /// Return the requested size.
    constexpr std::size_t get() const {
      return sz;
    }

  private:
    std::size_t sz;
    bool hard;
  };
  using Field = field<size_request, single>;
};
struct borrow_base {
  using Claim = std::size_t;
  using Claims = std::vector<Claim>;
  static constexpr Claim nil = -1;
};
/// \}
} // namespace flecsi::data

/*----------------------------------------------------------------------------*
  This section works with the build system to select the correct backend
  implemenation for the data model.
 *----------------------------------------------------------------------------*/

#if FLECSI_BACKEND == FLECSI_BACKEND_legion

#include "flecsi/data/leg/policy.hh"

#elif FLECSI_BACKEND == FLECSI_BACKEND_mpi

#include "flecsi/data/mpi/policy.hh"

#elif FLECSI_BACKEND == FLECSI_BACKEND_hpx

#include "flecsi/data/hpx/policy.hh"

#endif // FLECSI_BACKEND

#endif
