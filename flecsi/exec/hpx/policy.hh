// Copyright (c) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_EXEC_HPX_POLICY_HH
#define FLECSI_EXEC_HPX_POLICY_HH

#include <hpx/modules/collectives.hpp>

#include "flecsi/exec/future.hh"
#include "flecsi/exec/hpx/fold.hh"
#include "flecsi/exec/launch.hh"
#include "flecsi/exec/params.hh"
#include "flecsi/exec/scheduler.hh"
#include "flecsi/exec/tracer.hh"
#include "flecsi/flog.hh"

#include <cstddef>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility> // forward
#include <variant> // monostate, etc.

namespace flecsi {
namespace exec {
namespace detail {
template<class T>
struct reset_guard { // Clang 17.0.6 warns about this as a local class
  ~reset_guard() {
    t.reset();
  }
  T & t;
};
} // namespace detail

template<auto & F, class Reduction, TaskAttributes Attributes, typename... Args>
auto
scheduler_predicated::launch(Args &&... args) {
  using launch = exec::launch<F, Attributes>;
  using R = typename launch::Return;

  // The predicate future gating execution (invalid == always run).
  ::hpx::shared_future<bool> pred;
  if(fut.valid())
    pred = fut.backend();

  // replace arguments in args, for example, field_reference -> accessor.
  auto params = launch::params(std::forward<Args>(args)...);

  // Now we have accessors, we need to bind the accessor to real memory for the
  // data field. We also need to patch up default conversion from args to
  // params, especially for the future<>. This is being achieved by creating the
  // prolog<> instances below.

  // The prolog will calculate dependencies between tasks based on the
  // attributes associated with the arguments.
  auto [bound_params, ds] = launch::prepare(params, args...);

  if constexpr(launch::mpi)
    scheduler::instance->wait();

  const auto delay = [&](auto && f) {
    static constexpr bool need_comm =
      !std::is_invocable_v<decltype(f), decltype(params) &&>;
    // The apply_delayed_prolog is run after all dependencies for the embedded
    // task f have been satisfied.
    auto apply_delayed_prolog =
      [f = std::forward<decltype(f)>(f),
        params = std::optional(std::forward<decltype(params)>(params))](
        auto & regions_partitions, run::communicator * comm) mutable noexcept {
        // Destroy parameters (especially mutators) deterministically:
        detail::reset_guard<decltype(params)> g{params};

        // The bind_parameters constructor will possibly schedule additional
        // steps to run during destruction that require execution after the task
        // finished running (reduction operations).
        bind_parameters<launch::proc> provide_storage(
          *params, comm, regions_partitions);

        if(launch::mpi) // after possibly creating a communicator
          ::hpx::distributed::barrier::synchronize();
        if constexpr(need_comm)
          return std::forward<decltype(f)>(f)(*comm, std::move(*params));
        else
          return std::forward<decltype(f)>(f)(std::move(*params));
      };
    if(need_comm)
      bound_params.request_comm();
    auto ret = std::make_from_tuple<future<R,
      std::is_void_v<Reduction> && !decltype(ds)::single
        ? launch_type_t::index
        : launch_type_t::single>>(std::move(bound_params)
        .template delay_execution<R>(
          util::symbol<F>(), std::move(apply_delayed_prolog), pred));
    bound_params.set_future(ret.depend());
    if(launch::sync)
      ret.wait();
    else
      parent->enqueue(ret.backend());
    return ret;
  };

  constexpr auto delayed_apply = [](auto && params) {
    return launch::call(std::forward<decltype(params)>(params));
  };

  if constexpr(decltype(ds)::single) {
    const bool root = flecsi::run::context::instance().process() == 0;
    if constexpr(std::is_void_v<R>) {
      if(root) {
        return delay(delayed_apply);
      }
      else {
        return delay([](auto &&) {});
      }
    }
    else {
      return delay([root](run::communicator & comm, auto && params) {
        using namespace ::hpx::collectives;
        if(root) {
          return broadcast_to(comm.comm(),
            launch::call(std::forward<decltype(params)>(params)),
            comm.gen())
            .get();
        }
        else {
          return broadcast_from<R>(comm.comm(), comm.gen()).get();
        }
      });
    }
  }
  else {
    flog_assert(ds.get() == run::context::instance().processes(),
      "HPX backend supports only per-process index launches");

    if constexpr(!std::is_void_v<Reduction>) {
      static_assert(!std::is_void_v<R>, "cannot reduce void results");

      return delay([](run::communicator & comm, auto && params) {
        using namespace ::hpx::collectives;
        return all_reduce(comm.comm(),
          launch::call(std::forward<decltype(params)>(params)),
          exec::fold::wrap<Reduction>{},
          comm.gen())
          .get();
      });
    }
    else
      return delay(delayed_apply);
  }
} // scheduler_predicated::launch

} // namespace exec

void
scheduler::wait() {
  if(sync) {
    queue.clear();
    ::hpx::distributed::barrier::synchronize();
  }
  else
    run::context::instance().termination_detection();
}

} // namespace flecsi

#endif // FLECSI_EXEC_HPX_POLICY_HH
