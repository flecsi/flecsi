// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_EXEC_LEG_POLICY_HH
#define FLECSI_EXEC_LEG_POLICY_HH

#include "flecsi/exec/future.hh"
#include "flecsi/exec/launch.hh"
#include "flecsi/exec/leg/fold.hh"
#include "flecsi/exec/leg/task.hh"
#include "flecsi/exec/leg/tracer.hh"
#include "flecsi/exec/params.hh"
#include "flecsi/exec/scheduler.hh"
#include "flecsi/run/backend.hh"
#include "flecsi/util/demangle.hh"
#include "flecsi/util/function_traits.hh"
#include <flecsi/flog.hh>

#include <functional>
#include <memory>
#include <type_traits>

#include <legion.h>

namespace flecsi {
namespace exec {
/// \defgroup legion-execution Legion Execution
/// Potentially remote task execution.
/// \ns{exec::leg}.
/// \ingroup execution
/// \{

template<auto & F, class Reduction, TaskAttributes Attributes, typename... Args>
auto
scheduler_predicated::launch(Args &&... args) {
  using namespace Legion;
  using launch = exec::launch<F, Attributes>;
  using return_t = typename launch::Return;

  auto & flecsi_context = run::context::instance();
  auto legion_runtime = Legion::Runtime::get_runtime();
  auto legion_context = Legion::Runtime::get_context();
  util::any any;
  auto & params =
    any.emplace(leg::parameters(launch::params(std::forward<Args>(args)...)));
  auto [pro, domain_size] =
    launch::prepare(params.params, std::forward<Args>(args)...);
  params.which = std::move(pro).bindings();
  if(pro.group)
    run::context_t::register_group_shard(pro.group->size());
  std::optional<leg::parameters<typename launch::Params>> sync_params;
  std::vector<std::byte> buf;
  if constexpr(launch::sync) {
    // We can own the parameters for a synchronous launch, but we can't store
    // the various pointers to them in the one TaskArgument.
    flecsi_context.sync_params = &sync_params.emplace(std::move(params));
  }
  buf = util::serial::put_tuple(flecsi_context.params.add(
    launch::sync ? util::any{} : std::move(any), std::move(pro.group), [&] {
      if constexpr(decltype(domain_size)::single)
        return 1;
      else
        return domain_size.get();
    }()));

  // Replace the MPI "processor type" with an actual flag:
  const auto task = leg::task_id<leg::task_wrapper<launch>,
    (launch::mpi ? (Attributes & ~processor_mask) | loc : Attributes),
    launch::concurrent>;

  const auto add = [&](auto & l) {
    if constexpr(!std::is_void_v<return_t>)
      if(fut.valid())
        l.set_predicate_false_future(Future::from_value<return_t>(return_t()));
    l.region_requirements = std::move(pro).region_requirements();
    l.futures = std::move(pro).futures();
    switch(launch::proc) {
      case processor::toc:
        l.tag = run::mapper::gpu;
        break;
      case processor::omp:
        l.tag = run::mapper::omp;
        break;
      // Null default is added to suppress warning for other enumerators that
      // do nothing
      default:
        break;
    }
  };

  auto ret = [&] {
    const TaskArgument ta(buf.data(), buf.size());
    Predicate pred = Predicate::TRUE_PRED, anti;

    if(fut.valid()) {
      pred =
        legion_runtime->create_predicate(legion_context, fut.legion_future_);
      anti = legion_runtime->predicate_not(legion_context, pred);
    }
    const auto nop = leg::task_id<leg::nop_task, 0, false>;

    if constexpr(decltype(domain_size)::single) {
      if(fut.valid())
        legion_runtime->execute_task(
          legion_context, TaskLauncher(nop, ta, anti));

      TaskLauncher launcher(task, ta, pred);
      add(launcher);

      return future<return_t>{
        {}, legion_runtime->execute_task(legion_context, launcher)};
    }
    else {
      const Domain dom(0, static_cast<coord_t>(domain_size.get()) - 1);
      if(fut.valid())
        legion_runtime->execute_index_space(
          legion_context, IndexTaskLauncher(nop, dom, ta, {}, anti));
      IndexTaskLauncher launcher(task, dom, ta, {}, pred);
      add(launcher);
      launcher.point_futures.assign(
        pro.future_maps().begin(), pro.future_maps().end());

      if(launch::matched)
        launcher.tag |= run::mapper::force_rank_match;
      launcher.concurrent = launch::concurrent;
      if(launch::mpi)
        scheduler::instance->wait();

      if constexpr(!std::is_void_v<Reduction>)
        return future<return_t>{{},
          legion_runtime->execute_index_space(legion_context,
            launcher,
            fold::wrap<Reduction, return_t>::REDOP_ID)};
      else
        return future<return_t, launch_type_t::index>{
          legion_runtime->execute_index_space(legion_context, launcher)};
    }
  }();
  pro.set_future(ret.depend());
  if(launch::sync)
    ret.wait();
  else
    parent->enqueue(ret.legion_future_);
  return ret;
} // scheduler_predicated::launch

/// \}
} // namespace exec

void
scheduler::wait() {
  if(sync)
    queue.clear(); // issues wait_all_results
  else
    Legion::Runtime::get_runtime()->issue_execution_fence(
      Legion::Runtime::get_context());
}

} // namespace flecsi

#endif
