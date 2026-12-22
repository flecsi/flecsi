// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_EXEC_LEG_TASK_HH
#define FLECSI_EXEC_LEG_TASK_HH

#include "flecsi/exec/params.hh"
#include "flecsi/exec/task_attributes.hh"
#include "flecsi/run/backend.hh"
#include "flecsi/util/common.hh"
#include "flecsi/util/function_traits.hh"
#include <flecsi/flog.hh>

#include <legion.h>

#include <regex>
#include <string>
#include <utility>

namespace flecsi::exec::leg {
/// \addtogroup legion-execution
/// \{
using run::leg::task;

namespace detail {
template<typename R, task<R> *, TaskAttributes, bool>
void register_task();

} // namespace detail

/*!
  Arbitrary index for each task.

  @tparam F Legion task function.
  @tparam A task attributes mask
 */

template<auto & F, TaskAttributes A, bool C>
// 'extern' works around GCC bug #96523
extern const Legion::TaskID task_id =
  (run::context::register_init(
     detail::register_task<typename util::function_t<F>::return_type, F, A, C>),
    Legion::Runtime::generate_static_task_id());

template<typename RETURN, task<RETURN> * TASK, TaskAttributes A, bool C>
void
detail::register_task() {
  constexpr auto processor_type = mask_to_processor_type(A);
  static_assert(
    processor_type != processor::mpi, "Legion tasks cannot use MPI");

  std::string name = util::symbol<*TASK>();

  // extract wrapped task
  constexpr char wrapper_prefix[] = "flecsi::exec::launch<";
  if(name.rfind(wrapper_prefix, 0) == 0) {
    auto wrap_end = name.rfind(',', name.rfind("u>::Return flecsi::exec::leg"));
    name = name.substr(
      sizeof(wrapper_prefix) - 1, wrap_end - sizeof(wrapper_prefix) + 1);
  }

  // replace known layouts
  const std::array<std::string, 6> layouts = {
    "raw", "single", "dense", "ragged", "sparse", "particle"};
  std::regex layout_regex{
    "(^|[^\\w:_])flecsi::data::accessor<\\(flecsi::data::layout\\)(\\d+)"};
  std::smatch m;

  while(std::regex_search(name, m, layout_regex)) {
    name.replace(m[0].first,
      m[0].second,
      std::string(m[1]) + "flecsi::data::accessor<" + layouts[std::stoi(m[2])]);
  }

  std::string sig = name;
  name = util::strip_return_type(util::strip_parameter_list(name));

  // hash signature and attach to short name
  std::stringstream ss;
  auto hash = std::hash<std::string>{}(sig);
  ss << name << " # " << std::hex << hash;
  name = ss.str();

  flecsi::run::context::instance().task_names()[name] = sig;

  Legion::TaskVariantRegistrar registrar(task_id<*TASK, A, C>, name.c_str());
  Legion::Processor::Kind kind;
  switch(processor_type) {
    case processor::toc:
      kind = Legion::Processor::TOC_PROC;
      break;
    case processor::omp:
      kind = Legion::Processor::OMP_PROC;
      break;
    default:
      kind = Legion::Processor::LOC_PROC;
      break;
  }

  registrar.add_constraint(Legion::ProcessorConstraint(kind));

  registrar.set_leaf(A & leaf || ~A & inner);
  registrar.set_inner(A & inner);
  registrar.set_concurrent(C);

  /*
    This section of conditionals is necessary because there is still
    a distinction between void and non-void task registration with
    Legion.
   */

  if constexpr(std::is_same_v<RETURN, void>) {
    Legion::Runtime::preregister_task_variant<TASK>(registrar, name.c_str());
  }
  else {
    Legion::Runtime::preregister_task_variant<RETURN, TASK>(
      registrar, name.c_str());
  } // if
}

template<class P>
struct parameters {
  parameters(P p) : params(std::move(p)) {}
  template<class Q>
  parameters(parameters<Q> && q)
    : params(exec::detail::convert<P>(std::move(q.params))),
      which(std::move(q.which)) {}

  P params;
  bindings which;
};

template<class... PP>
auto
bind_tuple(const std::tuple<PP...> & tup) { // to deduce a pack
  // Copy only those elements that need to be modified per point task:
  return std::tuple<
    std::conditional_t<exec::detail::must_bind_v<PP>, PP, const PP &>...>(tup);
}

template<class L> // an exec::launch specialization
typename L::Return
task_wrapper(const Legion::Task * task,
  const std::vector<Legion::PhysicalRegion> & regions,
  Legion::Context context,
  Legion::Runtime * runtime) noexcept {
  using Params = typename L::Params;
  auto & c = run::context::instance();
  const auto exec = c.params.execute(run::index(*task));

  const auto call = [&](auto & p) {
    auto && ours = [&p]() -> decltype(auto) {
      if constexpr(L::matched)
        if constexpr(L::mapped)
          return (p.params); // avoid double-moves
        else
          return std::move(p.params);
      else
        return bind_tuple(p.params);
    }();
    bind_parameters<L::proc>(ours,
      runtime,
      context,
      regions,
      task->futures,
      p.which,
      exec.get_group() ? exec.get_group()->size() : 0);
    const auto f = [&] { return L::call(std::forward<decltype(ours)>(ours)); };
    if constexpr(L::mpi) {
      if constexpr(std::is_void_v<typename L::Return>)
        c.mpi_call(f);
      else {
        std::optional<typename L::Return> result;
        c.mpi_call([&] { result.emplace(f()); });
        return std::move(*result);
      }
    }
    else
      return run::task_local_base::guard(), f();
  };

  if constexpr(L::sync) {
    return call(*static_cast<parameters<Params> *>(c.sync_params));
  }
  else {
    return call(exec.get<
      parameters<typename L::protocol::template param_storage_t<Params>>>());
  }
}

// Special task that consumes parameters without checking type
// Used for nop predicated tasks
inline void
nop_task(const Legion::Task * task,
  const std::vector<Legion::PhysicalRegion> &,
  Legion::Context,
  Legion::Runtime *) noexcept {
  run::context::instance().params.execute(run::index(*task));
}

/// \}
} // namespace flecsi::exec::leg

#endif
