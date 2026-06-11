// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

// Low-level HDF5 interface.

#ifndef FLECSI_IO_HDF5_HH
#define FLECSI_IO_HDF5_HH

#include <array>
#include <cstddef>
#include <cstdint>
#include <hdf5.h>
#include <mpi.h>
#include <stdexcept>
#include <utility>
#include <vector>

#include "flecsi/flog.hh"
#include "flecsi/util/demangle.hh"
#include "flecsi/util/mpi.hh"
#include "flecsi/util/serialize.hh"

/// \cond core
namespace flecsi {

namespace io::hdf5 {
/// \addtogroup io
/// \{
struct exception : std::runtime_error {
  using runtime_error::runtime_error;
};
template<auto & F, class... TT>
auto // hid_t or herr_t
test(TT &&... tt) {
  const auto ret = F(std::forward<TT>(tt)...);
  if(ret < 0)
    throw exception(util::symbol<F>());
  return ret;
}

struct init {
  init() {
    test<H5open>();
  }
  init(init &&) = delete;
  ~init() {
    test<H5close>();
  }
};

namespace detail {
struct id {
  explicit id(hid_t i = H5I_INVALID_HID) noexcept : h(i) {}
  id(id && h) noexcept : h(h.release()) {}

  explicit operator bool() const noexcept {
    return h >= 0;
  }
  operator hid_t() const noexcept {
    flog_assert(*this, "empty HDF5 ID");
    return h;
  }

protected:
  hid_t release() noexcept {
    return std::exchange(h, H5I_INVALID_HID);
  }
  void swap(id & i) noexcept {
    std::swap(h, i.h);
  }

private:
  hid_t h;
};

template<herr_t (&C)(hid_t)>
struct unique : id {
protected:
  using id::id;
  unique(unique &&) = default;
  ~unique() {
    if(*this)
      C(release()); // NB: error lost
  }

  unique & operator=(unique && h) & noexcept {
    unique(std::move(h)).swap(*this);
    return *this;
  }

public:
  void close() {
    if(*this)
      test<C>(release());
  }

  void swap(unique & h) noexcept {
    id::swap(h);
  }
};
} // namespace detail

struct plist : detail::unique<H5Pclose> {
  explicit plist(hid_t cls) : unique(test<H5Pcreate>(cls)) {}
};

struct file : detail::unique<H5Fclose> {
  file() = default;
  file(const char * f, bool create) : file(f, create, H5P_DEFAULT) {}
  file(const char * f, MPI_Comm comm, bool create)
    : file(f, create, [&] {
        plist ret(H5P_FILE_ACCESS);
        test<H5Pset_fapl_mpio>(ret, comm, MPI_INFO_NULL);
        return ret;
      }()) {}

private:
  file(const char * f, bool create, hid_t pl)
    : unique(create ? test<H5Fcreate>(f, H5F_ACC_TRUNC, H5P_DEFAULT, pl)
                    : test<H5Fopen>(f, H5F_ACC_RDWR, pl)) {}
};

struct group : detail::unique<H5Gclose> {
  group(hid_t f, const char * n, bool create)
    : unique(create ? [&] {
        if(H5Lexists(f, n, H5P_DEFAULT)) {
          return test<H5Gopen2>(f, n, H5P_DEFAULT);
        }
        return test<H5Gcreate2>(f, n, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
      }()
                    : test<H5Gopen2>(f, n, H5P_DEFAULT)) {}
};

struct dataset : detail::unique<H5Dclose> {
  dataset(hid_t l, const char * n, hid_t type, hid_t space)
    : unique(test<H5Dcreate2>(l,
        n,
        type,
        space,
        H5P_DEFAULT,
        H5P_DEFAULT,
        H5P_DEFAULT)) {}
  dataset(hid_t l, const char * n)
    : unique(test<H5Dopen2>(l, n, H5P_DEFAULT)) {}
};

struct dataspace : detail::unique<H5Sclose> {
  template<std::size_t N>
  explicit dataspace(const hsize_t (&s)[N])
    : unique(test<H5Screate_simple>(N, s, nullptr)) {}
  explicit dataspace(const dataset & d) : unique(test<H5Dget_space>(d)) {}
};

struct datatype : detail::unique<H5Tclose> {
  using unique::unique;
  explicit datatype(const dataset & d) : unique(test<H5Dget_type>(d)) {}

  static datatype bytes(hsize_t item_size) {
    return datatype(test<H5Tarray_create2>(H5T_NATIVE_B8, 1, &item_size));
  }
  static datatype copy(hid_t t) {
    return datatype(test<H5Tcopy>(t));
  }
};

template<typename T>
struct type_traits;

template<>
struct type_traits<bool> {
  static hid_t h5_type() {
    return H5T_NATIVE_HBOOL;
  }
};

template<>
struct type_traits<double> {
  static hid_t h5_type() {
    return H5T_NATIVE_DOUBLE;
  }
};

template<>
struct type_traits<int8_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_INT8;
  }
};

template<>
struct type_traits<uint8_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_UINT8;
  }
};

template<>
struct type_traits<int16_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_INT16;
  }
};

template<>
struct type_traits<uint16_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_UINT16;
  }
};

template<>
struct type_traits<int32_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_INT32;
  }
};

template<>
struct type_traits<uint32_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_UINT32;
  }
};

template<>
struct type_traits<int64_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_INT64;
  }
};

template<>
struct type_traits<uint64_t> {
  static hid_t h5_type() {
    return H5T_NATIVE_UINT64;
  }
};

template<>
struct type_traits<float> {
  static hid_t h5_type() {
    return H5T_NATIVE_FLOAT;
  }
};

namespace detail {
template<typename T>
concept has_h5_type = requires { type_traits<T>::h5_type(); };

inline auto &
registry() {
  // We do not attempt to support multiple H5close calls.
  static auto & fin = util::finalizer::make(
    [](void * p) { test<H5atclose>(util::finalizer::destroy, p); });
  return fin;
}
} // namespace detail

template<typename T>
datatype
get_datatype() {
  static_assert(util::bit_copyable_v<T>);
  if constexpr(detail::has_h5_type<T>) {
    return datatype::copy(type_traits<T>::h5_type());
  }
  else {
    return datatype::bytes(sizeof(T));
  }
}

template<typename T, typename U>
  requires(detail::has_h5_type<T> && detail::has_h5_type<U>)
struct type_traits<std::pair<T, U>> {
  using pair_type = std::pair<T, U>;

  static hid_t h5_type() {
    static const hid_t type = []() {
      datatype & id = detail::registry().push(
        datatype(test<H5Tcreate>(H5T_COMPOUND, sizeof(pair_type))));
      test<H5Tinsert>(
        id, "first", offsetof(pair_type, first), type_traits<T>::h5_type());
      test<H5Tinsert>(
        id, "second", offsetof(pair_type, second), type_traits<U>::h5_type());
      return hid_t(id);
    }();
    return type;
  }
};

template<typename T, std::size_t N>
  requires(detail::has_h5_type<T>)
struct type_traits<std::array<T, N>> {
  static hid_t h5_type() {
    static const hid_t type = []() {
      hsize_t dim = N;
      return hid_t(detail::registry().push(
        datatype(test<H5Tarray_create2>(type_traits<T>::h5_type(), 1, &dim))));
    }();
    return type;
  }
};

/// \}
} // namespace io::hdf5
} // namespace flecsi
/// \endcond

#endif
