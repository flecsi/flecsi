// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_EXEC_LEG_FUTURE_HH
#define FLECSI_EXEC_LEG_FUTURE_HH

#include "flecsi/run/backend.hh"

#include <legion.h>

namespace flecsi {

template<typename Return>
struct future<Return> : data::bind_tag {
  future<void> depend() const {
    return {{}, legion_future_};
  }

  void wait() {
    legion_future_.wait();
  } // wait

  Return get(bool silence_warnings = false) {
    if constexpr(std::is_same_v<Return, void>)
      return legion_future_.get_void_result(silence_warnings);
    else
      return legion_future_.get_result<Return>(silence_warnings);
  } // get

  bool valid() const {
    return legion_future_.exists();
  }

  Legion::Future legion_future_;
};

template<typename Return>
struct future<Return, exec::launch_type_t::index> {
  future<void, exec::launch_type_t::index> depend() const {
    return {legion_future_};
  }

  void wait(bool silence_warnings = false) {
    legion_future_.wait_all_results(silence_warnings);
  } // wait

  [[deprecated("pass to a task or use all")]] Return get(Color index = 0,
    bool silence_warnings = false) {
    if constexpr(std::is_same_v<Return, void>)
      return legion_future_.get_void_result(index, silence_warnings);
    else
      return legion_future_.get_result<Return>(index, silence_warnings);
  } // get
  auto all()
    requires(!std::is_void_v<Return>)
  {
    const Color n = size();
    std::vector<Return> ret;
    ret.reserve(n);
    for(Color i = 0; i < n; ++i)
      ret.push_back(legion_future_.get_result<Return>(i));
    return ret;
  }

  Color size() const {
    return legion_future_.get_future_map_domain().get_volume();
  }

  Legion::FutureMap legion_future_;
};

template<class Return>
future<std::remove_cvref_t<Return>>
make_future(Return && val) {
  return {{}, Legion::Future::from_value(std::forward<Return>(val))};
} // make_future

namespace exec {
struct fate {
  fate(auto f)
    : f(([&] { flog_assert(f.exists(), "future must exist"); }(),
        std::move(f))) {}
  fate(fate &&) = delete;
  ~fate() {
    std::visit(wait(), f);
  }

private:
  struct wait {
    void operator()(const Legion::Future & f) const {
      f.wait();
    }
    void operator()(const Legion::FutureMap & f) const {
      f.wait_all_results(); // NB: collective
    }
  };

  std::variant<Legion::Future, Legion::FutureMap> f;
};
} // namespace exec

} // namespace flecsi

#endif
