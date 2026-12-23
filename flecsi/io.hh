// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_IO_HH
#define FLECSI_IO_HH

#include "flecsi/config.hh"
#include "flecsi/data/backend.hh"
#include "flecsi/execution.hh"
#include "flecsi/flog.hh"
#include "flecsi/io/hdf5.hh"
#include "flecsi/run/context.hh"
#include "flecsi/topo/index.hh"
#include "flecsi/topo/size.hh"
#include "flecsi/util/constant.hh"
#include "flecsi/util/demangle.hh"
#include "flecsi/util/mpi.hh"
#include "flecsi/util/serialize.hh"

#include <concepts>
#include <cstddef>
#include <filesystem>
#include <format>
#include <hdf5.h>
#include <memory>
#include <ostream>
#include <span>
#include <string>
#include <vector>

namespace flecsi::io {
/// \defgroup io I/O
/// Checkpointing.
/// \ns{io}.
/// \{

template<bool>
struct cursor;

/// A set of files to which a \c checkpoint can be saved or from
/// which it can be loaded.
struct checkpoint_file {
  /// Open a fileset.
  /// \tparam W create files (otherwise open existing files)
  /// \param filename name of the file; if there is more than one file, the
  ///   file group number is inserted before the extension
  /// \param procs_per_file number of processes that share each file
  template<bool W>
  static checkpoint_file open(std::filesystem::path filename,
    Color procs_per_file) {
    auto new_color = util::mpi::rank() / procs_per_file;
    if(procs_per_file < static_cast<Color>(util::mpi::size())) {
      filename.replace_extension(
        std::format("{}{}", new_color, filename.extension().string()));
    }
    auto hcomm = util::mpi::comm::split(MPI_COMM_WORLD, new_color);
    return {{filename.c_str(), hcomm, W}, std::move(hcomm)};
  }

private:
  template<bool>
  friend struct cursor;

  checkpoint_file(hdf5::file h, util::mpi::comm c)
    : handle(std::move(h)), hcomm(std::move(c)) {}

  hdf5::file handle;
  util::mpi::comm hcomm;
};

/// \cond core

// A finger to a group in a checkpoint_file.
template<bool W>
struct cursor {
  explicit cursor(scheduler & s, checkpoint_file & f)
    : sch(s), hfile(f), grp(hfile.handle, "/", false) {}

  scheduler & get_scheduler() const {
    return sch;
  }

  cursor operator/(const std::string & group_name) const {
    return {*this, group_name};
  }

  template<typename T>
  void checkpoint_object(const std::string & name, T && value) const {
    using D = std::remove_reference_t<T>;
    static_assert(W || (!std::is_const_v<D> && std::is_lvalue_reference_v<T>));

    if constexpr(util::bit_copyable_v<D>)
      checkpoint(
        name,
        std::span(&value, 1),
        [&]() -> hsize_t { return util::mpi::size(hfile.hcomm); },
        util::mpi::rank(hfile.hcomm));
    else {
      std::vector<std::byte> buffer;
      if(W)
        buffer = util::serial::put_tuple(value);

      hsize_t sz = buffer.size();

      checkpoint_object(std::format("{}_sizes", name), sz);
      if(!W) {
        buffer.resize(sz);
      }
      checkpoint(name, std::span(buffer));

      if constexpr(!W)
        value = util::serial::read(buffer)->get<D>();
    }
  }

  template<typename P>
  inline void checkpoint_topology(std::unique_ptr<topology<P>> & topo) const {
    if constexpr(W) {
      checkpoint_object("coloring", topo->checkpoint(*this));
    }
    else {
      typename P::coloring coloring;
      checkpoint_object("coloring", coloring);
      topo = std::make_unique<topology<P>>(sch, std::move(coloring));
      topo->checkpoint(*this);
    }
    P::checkpoint([&](const std::string & nm, const auto & f) {
      checkpoint_field(*topo, nm, f);
    });
  }

  template<typename P, class F>
  inline void checkpoint_field(topology<P> & topo,
    const std::string & field_name,
    const F & f) const {
    using type = typename F::Field::value_type;
    constexpr auto layout = F::Field::layout;
    constexpr auto space = F::space;

    using field_type =
      std::conditional_t<layout == data::ragged || layout == data::sparse,
        data::ragged_row,
        type>;

    auto cur = *this / std::format("space_{}", util::to_underlying(space));

    if constexpr(std::is_same_v<topo::global_base, typename P::base>) {
      if constexpr(W) {
        sch
          .execute<extract_and_write_global_field<field_type>>(exec::on,
            &cur,
            f(topo).template cast<data::raw>(),
            field_name,
            exec::group::world(),
            exec::launch_domain{sch.runtime().processes()})
          .wait();
      }
      else {
        auto field_size = topo.size().second;
        std::vector<field_type> buffer(field_size);
        const std::span span(buffer);
        cur.checkpoint(field_name, maybe(!sch.runtime().process(), span));
        sch.execute<write_buffer_to_global_field<field_type>>(std::move(buffer),
          f(topo).template cast<data::raw>(),
          exec::group::world());
      }
    }
    else {
      auto lm = data::launch::make(sch, topo);
      constexpr PrivilegeCount N = P::template privilege_count<space>;

      sch
        .execute<checkpoint_field_from_index_space_task<field_type, N>>(&cur,
          f(lm).template cast<data::raw, field_type>(),
          field_name,
          topo.colors(),
          exec::group::world())
        .wait();

      if constexpr(layout == data::ragged || layout == data::sparse) {
        using elements_type = field<type, layout>::base_type::value_type;
        (*this / "ragged" /
          std::format("space_{}", util::to_underlying(space)) / "elements")
          .template checkpoint_resizable_container<elements_type>(
            field_name, f(topo).get_elements(), f.fid);
      }
    }
  }

  // For fields that each have their own topo::array subtopology:
  template<typename P, class F>
  inline void checkpoint_array_field(topology<P> & topo,
    const std::string & field_name,
    const F & f) const {
    using type = typename F::Field::value_type;
    (*this / "array" / "elements")
      .template checkpoint_resizable_container<type>(field_name, topo, f.fid);
  }

private:
  cursor(const cursor & p, const std::string & path)
    : sch(p.sch), hfile(p.hfile), grp(p.grp, path.c_str(), W) {}

  template<class T>
  static T maybe(bool b, T t) {
    return b ? t : T();
  }

  template<class T, class N, class S>
  void checkpoint_space(const std::string & nm,
    std::span<T> span,
    N && n,
    S && s) const {
    static_assert(W || !std::is_const_v<T>);
    using namespace hdf5;

    const datatype t = get_datatype<std::remove_const_t<T>>();
    const dataset set =
      W ? dataset(grp, nm.c_str(), t, dataspace({std::forward<N>(n)()}))
        : dataset(grp, nm.c_str());
    const dataspace mine(set);
    std::forward<S>(s)(mine);
    const plist xfer(H5P_DATASET_XFER);
    test<H5Pset_dxpl_mpio>(xfer, H5FD_MPIO_COLLECTIVE);
    test<*util::conditional_v<W, H5Dwrite, H5Dread>>(
      set, t, dataspace({span.size()}), mine, xfer, span.data());
  }
  // For concatenated output:
  template<class T, class N>
  void checkpoint(const std::string & nm,
    std::span<T> span,
    N && n,
    hsize_t off) const {
    checkpoint_space(
      nm, span, std::forward<N>(n), [&](const hdf5::dataspace & s) {
        const hsize_t count = span.size();
        hdf5::test<H5Sselect_hyperslab>(
          s, H5S_SELECT_SET, &off, nullptr, &count, nullptr);
      });
  }
  template<class T>
  void checkpoint(const std::string & nm, std::span<T> span) const {
    checkpoint(
      nm,
      span,
      [&] { return util::mpi::all_reduce(span.size(), MPI_SUM, hfile.hcomm); },
      util::mpi::exscan(span.size(), 0, MPI_SUM, hfile.hcomm));
  }

  template<typename T>
  void checkpoint_multi(const std::string & field_name,
    const std::vector<std::span<T>> & color_spans,
    const std::vector<Color> & local_colors,
    const Color num_global_colors) const {
    static_assert(W || !std::is_const_v<T>);
    using namespace hdf5;

    std::vector<hsize_t> all_color_sizes(num_global_colors, 0);
    {
      const std::span acs(all_color_sizes);
      if constexpr(W) {
        for(size_t i = 0; i < local_colors.size(); ++i) {
          all_color_sizes[local_colors[i]] = color_spans[i].size();
        }
        util::mpi::all_reduce(acs, MPI_SUM, hfile.hcomm);
      }
      checkpoint(std::format("{}_color_sizes", field_name),
        maybe(!util::mpi::rank(hfile.hcomm), acs));
      if(!W)
        util::mpi::bcast(acs, 0, hfile.hcomm);
    }

    hsize_t local_total = 0;
    for(Color c : local_colors) {
      local_total += all_color_sizes[c];
    }

    std::vector<hsize_t> color_offsets(num_global_colors);
    hsize_t offset = 0;
    for(Color c = 0; c < num_global_colors; ++c) {
      color_offsets[c] = offset;
      offset += all_color_sizes[c];
    }
    hsize_t global_total = offset;

    std::span<T> buf;
    std::vector<std::remove_const_t<T>> local_buffer;
    for(auto s : color_spans)
      if(s.size()) {
        if(buf.size()) {
          local_buffer.reserve(local_total);
          local_buffer.assign(buf.begin(), buf.end());
          buf = {};
        }
        if(local_buffer.size())
          local_buffer.insert(local_buffer.end(), s.begin(), s.end());
        else
          buf = s;
      }

    checkpoint_space(
      field_name,
      local_buffer.size() ? local_buffer : buf,
      [&] { return global_total; },
      [&](const dataspace & file_dataspace_id) {
        bool has_selection = false;
        for(Color c : local_colors)
          if(hsize_t count = all_color_sizes[c]) {
            const hsize_t offset_arr[1] = {color_offsets[c]};
            const hsize_t count_arr[1] = {count};
            test<H5Sselect_hyperslab>(file_dataspace_id,
              has_selection ? H5S_SELECT_OR : H5S_SELECT_SET,
              offset_arr,
              nullptr,
              count_arr,
              nullptr);
            has_selection = true;
          }

        if(!has_selection) {
          test<H5Sselect_none>(file_dataspace_id);
        }
      });

    if constexpr(!W) {
      if(local_buffer.size())
        for(auto it = local_buffer.begin(); auto & span : color_spans) {
          const auto it0 = it;
          std::move(it0, it += span.size(), span.begin());
        }
    }
  }

  template<typename T, typename Container>
  inline void checkpoint_resizable_container(const std::string & field_name,
    Container & container,
    field_id_t elements_fid) const {
    checkpoint_object(std::format("{}_growth", field_name), container.growth);

    const Color num_colors = container.colors();
    std::vector<std::size_t> part_sizes(num_colors, 0);
    const auto grp = exec::group::world();

    auto lm = data::launch::make(sch, container);

    constexpr PrivilegeCount N = 1;
    const auto elems_multi_ref = data::
      multi_reference<T, data::raw, topo::policy_t<Container>, topo::elements>(
        elements_fid, lm);

    sch
      .execute<checkpoint_ragged_partition_size_task<T, N>>(
        this, &part_sizes, elems_multi_ref, field_name, num_colors, grp)
      .wait();

    if constexpr(!W) {
      sch
        .execute<restore_ragged_sizes_task>(
          exec::on, container.sizes(), &part_sizes, grp, exec::mapping::block())
        .wait();
      container.resize();
    }

    sch
      .execute<checkpoint_field_from_index_space_task<T, N>>(
        this, elems_multi_ref, field_name, num_colors, grp)
      .wait();
  }

  template<typename T>
  static void extract_and_write_global_field(exec::cpu s,
    const cursor * cur,
    typename field<T, data::raw>::template accessor<ro> a,
    const std::string & field_name,
    exec::group::concurrent,
    exec::launch_domain) noexcept {
    const std::span span(a.span());
    cur->checkpoint(field_name, maybe(!s.launch().index, span));
  }

  template<typename T>
  static void write_buffer_to_global_field(const std::vector<T> & buffer,
    typename field<T, data::raw>::template accessor<wo> a,
    exec::group::match) noexcept {
    auto span = a.span();
    std::copy(buffer.begin(), buffer.end(), span.begin());
  }

  template<class T>
  using spans = std::vector<std::span<util::maybe_const<W, T>>>;

  template<typename T, PrivilegeCount PC>
  static void checkpoint_field_from_index_space_task(const cursor * cur,
    data::multi<typename field<T,
      data::raw>::template accessor1<privilege_repeat<W ? ro : wo, PC>>> ma,
    const std::string & field_name,
    Color num_colors,
    exec::group::concurrent) noexcept {
    spans<T> color_spans;
    std::vector<Color> local_colors;
    for(auto [c, a] : ma.components()) {
      local_colors.push_back(c);
      color_spans.push_back(a.span());
    }

    cur->checkpoint_multi(field_name, color_spans, local_colors, num_colors);
  }

  static void restore_ragged_sizes_task(exec::cpu s,
    topo::resize::Field::accessor<wo> sizes_acc,
    const std::vector<std::size_t> * part_sizes,
    exec::group::match,
    exec::mapping::point) noexcept {
    sizes_acc->set((*part_sizes)[s.launch().index]);
  }

  template<typename T, PrivilegeCount PC>
  static void checkpoint_ragged_partition_size_task(const cursor * cur,
    std::vector<std::size_t> * part_sizes,
    data::multi<typename field<T,
      data::raw>::template accessor1<privilege_repeat<W ? ro : wo, PC>>> ma,
    const std::string & field_name,
    Color num_colors,
    exec::group::concurrent) noexcept {

    spans<std::size_t> color_size_spans;
    std::vector<Color> local_colors;

    for(auto [c, a] : ma.components()) {
      local_colors.push_back(c);
      if constexpr(W) {
        (*part_sizes)[c] = a.span().size();
      }
      color_size_spans.emplace_back(&(*part_sizes)[c], 1);
    }

    std::string part_size_name = std::format("{}_sizes", field_name);
    cur->checkpoint_multi(
      part_size_name, color_size_spans, local_colors, num_colors);
  }

  scheduler & sch;
  checkpoint_file & hfile;
  hdf5::group grp;
};

/// \endcond

/// Registry of topologies, fields, and other data to save to or restore from
/// a \c checkpoint_file.
struct manifest {
private:
  struct entry {
    entry(std::string name) : name(std::move(name)) {}
    virtual ~entry() = default;

    static std::string make_name(const std::optional<std::string> & s,
      std::string_view base,
      std::size_t n) {
      if(s) {
        if(s->starts_with('_'))
          flog_fatal("name " << std::quoted(*s) << " begins with _");
        return *s;
      }
      return std::format("_{}_{}", base, n);
    }

    using vec = std::vector<std::unique_ptr<entry>>;

    template<bool W>
    static void all(const entry::vec & v, const cursor<W> & c) {
      for(auto & p : v)
        p->checkpoint(c);
    }

  private:
    virtual void checkpoint(const cursor<true> &) const = 0;
    virtual void checkpoint(const cursor<false> &) const = 0;

  protected:
    std::string name;
  };

  template<typename T>
  struct custom : entry {
    custom(T & d, std::string name) : entry(std::move(name)), data(d) {}

  private:
    void checkpoint(const cursor<true> & cur) const override {
      cur.checkpoint_object(name, data);
    }
    void checkpoint(const cursor<false> & cur) const override {
      cur.checkpoint_object(name, data);
    }

    T & data;
  };

  template<class P>
  struct topology;

  template<class P, class F>
  struct field : entry {
    field(const topology<P> & topo, const F & f, std::string name)
      : entry(std::move(name)), topo(topo), fld(f) {}

  private:
    void checkpoint(const cursor<true> & cur) const override {
      go(cur);
    }
    void checkpoint(const cursor<false> & cur) const override {
      go(cur);
    }

    void go(auto & cur) const {
      cur.checkpoint_field(*topo.topo, name, fld);
    }

    const topology<P> & topo;
    const F & fld;
  };

  /// Registry of fields for a topology instance.
  template<class P>
  struct topology : entry {
    topology(std::unique_ptr<flecsi::topology<P>> & topo, std::string name)
      : entry(std::move(name)), topo(topo) {}

    /// Add a field to a checkpoint.
    /// \param f field definition
    /// \param field_name must not begin with \c _
    /// \return this object
    template<typename F>
      requires std::same_as<typename F::Topology, P>
    topology & add(const F & f,
      std::optional<std::string> field_name = std::nullopt) {
      fields.push_back(std::make_unique<field<P, F>>(
        *this, f, entry::make_name(field_name, "field", f.fid)));
      return *this;
    }

    /// Add a field to a checkpoint.
    /// \tparam F field definition
    /// \return this object
    template<auto & F>
      requires std::
        same_as<typename std::remove_reference_t<decltype(F)>::Topology, P>
      topology & add() {
      return add(F, util::symbol<F>());
    }

  private:
    void checkpoint(const cursor<true> & cur) const override {
      go(cur);
    }
    void checkpoint(const cursor<false> & cur) const override {
      go(cur);
    }

    template<class T, class F>
    friend struct field;

    template<bool W>
    void go(const cursor<W> & cur) const {
      cursor<W> t = cur / name;
      t.checkpoint_topology(topo);
      all(fields, t);
    }

    std::unique_ptr<flecsi::topology<P>> & topo;
    entry::vec fields;
  };

public:
  /// Register a topology; on restart, it is reallocated from the saved
  /// coloring.
  /// \param name must not begin with \c _
  /// \note The \c ntree topology is not supported.
  template<class P>
  topology<P> & add(std::unique_ptr<flecsi::topology<P>> & topo,
    std::optional<std::string> name = std::nullopt) {
    auto ptr = std::make_unique<topology<P>>(
      topo, entry::make_name(name, "topology", topologies.size()));
    auto & ret = *ptr;
    topologies.push_back(std::move(ptr));
    return ret;
  }

  /// Register custom data; on restart, it is assigned from the saved value.
  /// \param name must not begin with \c _
  /// \tparam T \ref serial "serializable"
  template<typename T>
  void add(T & d, std::optional<std::string> name = std::nullopt) {
    data.push_back(std::make_unique<custom<T>>(
      d, entry::make_name(name, "data", data.size())));
  }

  /// Transfer data to or from a fileset.
  /// \tparam W write
  template<bool W>
  void checkpoint(scheduler & s, checkpoint_file & file) const {
    cursor<W> out(s, file);
    entry::all(topologies, out / "topologies");
    entry::all(data, out / "data");
  }
  /// \overload
  template<bool W>
  void checkpoint(scheduler & s, checkpoint_file && file) const {
    checkpoint<W>(s, file);
  }

private:
  entry::vec topologies, data;
};

/// \}

} // namespace flecsi::io

// To avoid circularity:
namespace flecsi::topo {
template<class P>
template<bool W>
auto
topology<P, user_base>::checkpoint(const io::cursor<W> & cur) {
  if constexpr(W)
    return checkpoint(cur.get_scheduler());
}
} // namespace flecsi::topo

#endif // FLECSI_IO_HH
