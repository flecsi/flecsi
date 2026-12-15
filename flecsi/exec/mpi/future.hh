// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_EXEC_MPI_FUTURE_HH
#define FLECSI_EXEC_MPI_FUTURE_HH

#include "flecsi/run/backend.hh"
#include "flecsi/util/mpi.hh"

namespace flecsi {

namespace detail {
struct future_base {
  inline future<void> depend() const;
};
struct future_index {
  inline future<void, exec::launch_type_t::index> depend() const;
  void wait(bool = false) {
    util::mpi::test(MPI_Barrier(MPI_COMM_WORLD));
  }
  Color size() const {
    return run::context::instance().processes();
  }
};
} // namespace detail

template<typename R>
struct future<R> : detail::future_base {
  // Provide value semantics:
  future() = default; // for partially constructed task parameters
  future(const future &) = default;
  future & operator=(const future &) & = default;

  void wait() {
    get();
  }

  [[nodiscard]] R & get(bool = false) {
    return (*fut)();
  }

  auto * operator->() {
    return fut.get();
  }

  // To avoid competing with the copy constructor:
  template<class... PP>
  static future make(PP &&... pp) {
    return future(
      std::make_shared<util::mpi::future<R>>(std::forward<PP>(pp)...));
  }

  bool valid() const {
    return static_cast<bool>(fut);
  }

private:
  using pointer = std::shared_ptr<util::mpi::future<R>>;

  future(pointer p) : fut(std::move(p)) {}

  // Note: flecsi::future needs to be copyable and passed by value to user tasks
  // and .wait()/.get() called. See future.cc unit test for such a use case.
  pointer fut;
};

template<>
struct future<void> : detail::future_base {
  void wait() {
    get();
  }
  void get(bool = false) {
    util::mpi::test(MPI_Barrier(MPI_COMM_WORLD));
  }
};

template<typename R>
struct future<R, exec::launch_type_t::index> : detail::future_index {
  explicit future(R r) : result(std::move(r)) {}

  [[deprecated("pass to a task or use all")]] [[nodiscard]] R
  get(Color index = 0, bool = false) {
    const auto b = [&](R & r) {
      util::mpi::test(
        MPI_Bcast(&r, 1, util::mpi::type<R>(), index, MPI_COMM_WORLD));
    };
    if(run::context::instance().process() == index) {
      b(result);
      return result;
    }
    R ret;
    b(ret);
    return ret;
  }
  auto all() {
    return util::mpi::all_gatherv(result);
  }

  R result;
};

template<>
struct future<void, exec::launch_type_t::index> : detail::future_index {
  [[deprecated("pass to a task or use all")]] void get(Color = 0,
    bool = false) {
    wait();
  }
};

future<void>
detail::future_base::depend() const {
  return {};
}

future<void, exec::launch_type_t::index>
detail::future_index::depend() const {
  return {};
}

template<class Return>
future<std::remove_cvref_t<Return>>
make_future(Return && val) {
  return future<std::remove_cvref_t<Return>>::make(std::forward<Return>(val));
} // make_future

namespace exec {
struct fate { // not actually used
  fate(fate &&) = delete;
};
} // namespace exec

} // namespace flecsi

#endif
