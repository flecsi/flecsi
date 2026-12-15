// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_EXEC_FUTURE_HH
#define FLECSI_EXEC_FUTURE_HH

#include "flecsi/config.hh"
#include "flecsi/data/tags.hh"
#include "flecsi/util/types.hh" // Color

#include <type_traits>
#include <vector>

#include <variant>

namespace flecsi {
/// \addtogroup execution
/// \{

namespace exec {
/// \addtogroup execution
/// \{

/// Selects a type of \c future.
/// That it is a type is \b deprecated; it will become a namespace.
/// \ingroup execution
enum class launch_type_t {
  /// A future from a reduction or single task.
  single,
  /// A future from a non-reduction index task.
  index
};

#ifdef DOXYGEN // implemented per-backend
/// \if core
/// Waits on a task upon destruction.
/// \endif
struct fate {
  /// Immovable.
  fate(fate &&) = delete;
  /// Blocks until all task instances that run on this process have executed.
  ~fate();
};
#endif

/// \}
} // namespace exec

/// The type of the second template parameter for \c future.
/// That it identifies the particular type shown is \b deprecated.
/// \ns.
/// \showinitializer
using future_kind = exec::launch_type_t;

/*!
  \link future<Return> Single\endlink or \link
  future<Return,exec::launch_type_t::index> multiple\endlink future.

  A single future can be a task argument and parameter; the task runs only
  when the value is ready.
  A multi-valued future may be passed to a task expecting a single one
  (which is then executed once with each value).

  @tparam Return The return type of the task.
  @tparam Launch FleCSI launch type: single/index.
  \ns.
*/
template<typename Return, future_kind Launch = exec::launch_type_t::single>
struct future;

/// \}
} // namespace flecsi

#if FLECSI_BACKEND == FLECSI_BACKEND_legion

#include "flecsi/exec/leg/future.hh"

#elif FLECSI_BACKEND == FLECSI_BACKEND_mpi

#include "flecsi/exec/mpi/future.hh"

#elif FLECSI_BACKEND == FLECSI_BACKEND_hpx

#include "flecsi/exec/hpx/future.hh"

#endif // FLECSI_BACKEND

namespace flecsi {
#ifdef DOXYGEN // implemented per-backend
/// \addtogroup execution
/// \{

/// Single-valued future.
template<typename Return>
struct future<Return> {
  /// Wait on the task to finish.
  void wait();
  /// Get the task's result.
  [[nodiscard]] Return get(bool silence_warnings = false);
};

/// Multi-valued future from an index launch.
template<typename Return>
struct future<Return, exec::launch_type_t::index> {
  /// Wait on all the tasks to finish.
  void wait(bool silence_warnings = false);
  /// Get the result of one of the tasks.
  /// Note that all processes must select the same \a index.
  /// \deprecated Use \c all or pass to a task to process values in parallel.
  Return get(Color index = 0, bool silence_warnings = false);
  /// Get the results of all tasks.
  /// \note This member does not exist if \a Return is \c void.
  std::vector<Return> all();
  /// Get the number of tasks.
  Color size() const;
};

/// \cond core
/// Generate a new future from a value.  \ns.
template<class Return>
future<std::remove_cvref_t<Return>> make_future(Return &&);
/// \endcond

/// \}
#endif // DOXYGEN

namespace exec {
/// \addtogroup execution
/// \{

/// Serializes corresponding point tasks in successive index launches.
/// Declare a task parameter as a \c lease to accept it.
struct point_mutex : data::convert_tag {
  /// The featureless task parameter to accept a \c point_mutex.
  struct lease : data::bind_tag {};

  using Single = future<void>;
  using Index = future<void, launch_type_t::index>;
  using Future = std::variant<Single, Index>;

  /// Default constructible.
  point_mutex() = default;

  /// Movable.  The source object controls a new chain of index tasks.
  point_mutex(point_mutex && m) noexcept {
    std::swap(last, m.last);
  }
  point_mutex & operator=(point_mutex m) & noexcept {
    std::swap(last, m.last);
    return *this;
  }

  auto size() const {
    const auto p = std::get_if<Index>(&last);
    return p ? p->size() : std::optional<Color>();
  }

  auto get() && {
    return std::move(last);
  }
  void set(Future f) {
    last = std::move(f);
  }

private:
  Future last;
};

/// \}
} // namespace exec

} // namespace flecsi

#endif
