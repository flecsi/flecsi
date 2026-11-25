// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

// Forward declarations for task execution, for use by templated code on which
// the definition of launch depends.  Other clients must include execution.hh.

#ifndef FLECSI_EXEC_SCHEDULER_HH
#define FLECSI_EXEC_SCHEDULER_HH

#include "flecsi/exec/future.hh"
#include "flecsi/exec/task_attributes.hh"
#include "flecsi/util/types.hh" // Color

#include <list>
#include <memory>
#include <optional>
#include <utility>

namespace flecsi {

/// \addtogroup execution
/// \{

/*!
  Execute a reduction task.

  \ns.
  \deprecated Use \c scheduler::reduce with \c Attributes replacements.
 */
template<auto & Task,
  class Reduction,
  TaskAttributes Attributes = flecsi::loc | flecsi::leaf,
  typename... Args>
[[deprecated("use scheduler::reduce")]] [[nodiscard]] auto reduce(Args &&...);

/*!
  Execute a task.

  @tparam ATTRIBUTES    The task attributes mask.

  \ns.
  \deprecated Use \c scheduler::execute with \c ATTRIBUTES replacements.
 */

template<auto & TASK,
  TaskAttributes ATTRIBUTES = flecsi::loc | flecsi::leaf,
  typename... ARGS>
[[deprecated("use scheduler::execute")]]
auto
execute(ARGS &&... args) {
  return reduce<TASK, void, ATTRIBUTES>(std::forward<ARGS>(args)...);
} // execute

struct runtime;

namespace exec {

/// Common interface for launching tasks.
/// Available for \c scheduler and the result of \c scheduler::predicated.
template<class D>
struct scheduler_base {
  explicit scheduler_base(const flecsi::runtime & r) : r(r) {}
  /// Immovable.
  scheduler_base(scheduler_base &&) = delete;

  /// Launch a variant of a reduction task.
  template<class, class R, class... AA>
  [[nodiscard]] auto reduce(AA &&...);
  /// Launch a variant of a task.
  /// \tparam V like \c task_class
  template<class V, class... AA>
  auto execute(AA &&... aa) {
    return reduce<V, void>(std::forward<AA>(aa)...);
  }
  /// Execute a variant of a test task.
  template<class V, class... AA>
  [[nodiscard]] int test(AA &&... aa);

  /// Launch a reduction task.
  /// \tparam R reduction operation
  /// \return a \ref future providing the reduced return value
  /// \see \c execute about parameter and argument types.
  template<auto & F, class R, class... AA>
  [[nodiscard]] auto reduce(AA &&... aa) {
    return reduce<F, R, false>(std::forward<AA>(aa)...);
  }
  /// Launch a task.
  /// \tparam F Task function.
  ///   Its parameters must be copyable or references to const, movable types.
  ///   Any that is a pointer must be to a const type or to a function.
  /// \param aa The user-specified task arguments, implicitly converted to the
  ///   parameter types for \a F.
  ///   Certain FleCSI-defined parameter types accept particular, different
  ///   argument types that serve as selectors for information stored by the
  ///   backend; each type involved documents the correspondence.
  ///   User-defined classes can extend this mechanism by inheriting from
  ///   \c params_tag or \c arg_tag.
  ///   If a parameter and its argument are each (a reference to) a \c
  ///   std::vector, a \c std::optional, or a \c std::array, \c std::tuple or
  ///   \c std::variant (of the same size), their elements are treated as
  ///   separate parameters/arguments (with the unusual corollary that a
  ///   `std::vector<int>` matches a parameter of type `std::vector<long>`).
  /// \return a \ref future providing the value(s) returned from the task
  /// \warning Parameters are destroyed asynchronously, perhaps after the
  ///   future becomes ready.
  template<auto & F, class... AA>
  auto execute(AA &&... aa) {
    return reduce<F, void>(std::forward<AA>(aa)...);
  }
  /// Execute a test task.
  /// A test task must return an integer that is zero on success.
  /// \return zero on (complete) success
  /// \see \c execute about parameter and argument types.
  template<auto &, class... AA>
  [[nodiscard]] int test(AA &&...);

  /// Get the runtime (which created this scheduler).
  const flecsi::runtime & runtime() const {
    return r;
  }

private:
  template<auto &, class, bool, class... AA>
  auto reduce(AA &&...);
  template<auto &, class, processor, bool, class... AA>
  auto reduce(AA &&...);
  const flecsi::runtime & r;
};

struct scheduler_predicated : scheduler_base<scheduler_predicated> {
  explicit inline scheduler_predicated(scheduler & s,
    flecsi::future<bool> f = {});

  template<auto & F,
    class Reduction,
    TaskAttributes Attributes,
    typename... Args>
  auto launch(Args &&... args);

private:
  scheduler * parent;
  flecsi::future<bool> fut;
};

} // namespace exec

/// Launches tasks according to their execution-space (template) parameters.
/// An instance is passed to control-model actions that accept it.
struct scheduler : exec::scheduler_base<scheduler> {
  explicit scheduler(flecsi::runtime & r) : scheduler_base(r) {}
  /// Blocks until this process has finished its execution of all tasks
  /// launched by this object.
  ~scheduler() = default;

  /// Create a topology instance with specialization support.
  /// Calls the specialization's \c initialize on the topology instance.
  /// \param p where to store the topology
  /// \param c coloring
  /// \param aa further specialization-specific parameters
  /// \return the new instance
  template<class T, class... AA>
  auto & allocate(std::unique_ptr<topology<T>> & p,
    const typename T::coloring & c,
    AA &&... aa);

  /// Wait until all launched tasks have finished.
  inline void wait();

  // Will become a non-static member of runtime in 3.
  static std::optional<scheduler> instance;

  /// \if core
  /// Backend-specific task launch.  Delegates to a non-predicated
  /// \c exec::scheduler_predicated so that all launches share one code path.
  /// \endif
  template<auto & F,
    class Reduction,
    TaskAttributes Attributes,
    typename... Args>
  auto launch(Args &&... args) {
    return exec::scheduler_predicated(*this).launch<F, Reduction, Attributes>(
      std::forward<Args>(args)...);
  }

  /// Create a scheduler for a subsequence of tasks.
  /// It must not outlive this object.
  scheduler child() {
    return scheduler(this);
  }

  /// Create a predicated scheduler from a boolean future.
  /// The return value uses this object to launch tasks and so must not
  /// outlive it.
  /// \return a \c scheduler_base that executes tasks only if \a pred yields \c
  /// true (and otherwise produces value-initialized results)
  exec::scheduler_predicated predicated(flecsi::future<bool> pred) {
    return exec::scheduler_predicated(*this, std::move(pred));
  }

  void enqueue(const auto & f) { // a future<void, ...>, morally
    if(sync)
      queue.emplace_back(f);
  }

private:
  // The parameter type is a hint about the lifetime expectations.
  explicit scheduler(scheduler * p)
    : scheduler_base(p->runtime()), sync(true) {}

  bool sync = false;
  std::list<exec::fate> queue;
};
inline std::optional<scheduler> scheduler::instance;

exec::scheduler_predicated::scheduler_predicated(scheduler & s,
  flecsi::future<bool> f)
  : scheduler_base(s.runtime()), parent(&s), fut(std::move(f)) {}

namespace exec {
/// A task class that inherits from \c synchronous is executed synchronously.
/// Its parameters that are (const) references are bound directly to its
/// arguments (which then need not be movable).  It runs concurrently with
/// other tasks already launched; executing it returns a \c future that is
/// already ready.
/// \ingroup execution
struct synchronous {};
} // namespace exec

#ifdef DOXYGEN
/// Example task class which is not really implemented.
/// Inheriting from \c synchronous is optional.
struct task_class : exec::synchronous {
  /// A task can be a static member function.
  /// Parameters and return type can vary.
  /// \param s execution space, if desired
  static void task(exec::cpu s) noexcept;

  /// A task can be a static member function template.
  /// Parameters and return type can vary.
  /// An unspecified specialization that is not deleted is launched.
  /// \tparam S execution \ref space
  ///   (\c exec::cpu, \c exec::gpu, or \c exec::omp)
  /// \param s only allowed signature variation among specializations
  template<class S>
  static void task(S s) noexcept;
};
#endif

namespace exec {
// Learn from backend whether a trace is supported, active, and not skipped.
inline bool is_tracing();
} // namespace exec

/// \}
} // namespace flecsi

#endif
