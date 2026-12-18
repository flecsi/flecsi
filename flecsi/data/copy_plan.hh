// Copyright (C) 2016, Triad National Security, LLC
// All rights reserved.

#ifndef FLECSI_DATA_COPY_PLAN_HH
#define FLECSI_DATA_COPY_PLAN_HH

#include "flecsi/data/backend.hh"
#include "flecsi/data/field.hh"
#include "flecsi/data/topology_accessor.hh"
#include "flecsi/exec/fold.hh"
#include "flecsi/exec/scheduler.hh"
#include "flecsi/runtime.hh"
#include "flecsi/topo/index.hh"
#include "flecsi/util/annotation.hh"
#include "flecsi/util/serialize.hh"

/// \cond core
namespace flecsi {

namespace data {
/// \addtogroup topology-data
/// \{
namespace detail {
struct intervals : topo::specialization<topo::array_category, intervals> {
  static const field<data::intervals::Value>::definition<intervals> field;
};
// Now that intervals is complete:
inline const field<data::intervals::Value>::definition<intervals>
  intervals::field;
} // namespace detail

/// Specifies a pattern of data movement among colors in an index space.
/// Copying within a color is permitted but unusual.
struct copy_plan {
  using Sizes = detail::intervals::coloring;

  template<class P, P::index_space S = P::default_space(), class D, class F>
  copy_plan(scheduler & s,
    topology<P> & t,
    const Sizes & ndests,
    D && dests, // function of a field reference for intervals
    F && src, // similarly for source points
    util::constant<S> = {})
    : dest_ptrs_(s, ndests),
      // In this first case we use a subtopology to create the
      // destination partition which supposed to be contiguous
      dest_(t.template get_region<S>(),
        dest_ptrs_,
        detail::intervals::field(dest_ptrs_).use(std::forward<D>(dests)).fid()),
      engine(t.template get_partition<S>(),
        dest_,
        pointers<P, S>(t).use(std::forward<F>(src)).fid()) {}

  template<exec::processor P = exec::processor::loc>
  void issue_copy(const copy_request::vec & ff) const {
    util::annotation::rguard<util::annotation::execute_task_copy_engine> ann;
    engine.copy<P>(ff);
  }

  // Return the field id of pointers
  template<class T, T::index_space S>
  static field_id_t get_field_id() {
    return pointers<T, S>.fid;
  }

  auto itvls() {
    return detail::intervals::field(dest_ptrs_);
  }

  template<class P, P::index_space S = P::default_space()>
  static auto ptrs(topology<P> & t, util::constant<S>) {
    return pointers<P, S>(t);
  }

private:
  detail::intervals::topology dest_ptrs_;
  intervals dest_;
  copy_engine engine;

  template<class T, T::index_space S>
  static inline const field<copy_engine::Point>::definition<T, S> pointers;
}; // struct copy_plan

namespace detail {

/*!
 This topology implements pipe-like communication in terms of our
 color-specific accessors by having one ghost index point for every edge in
 a directed communication graph.
*/
struct buffers_base {

  /// The coloring type describes the global directed communication graph
  /// [src_color][ith_communicating_color] = dest_color, where the outer
  /// index is over source colors and lists destination colors for each source.
  using coloring = std::vector<std::vector<Color>>;

  /// The buffer type stores the data array to be used for communication,
  /// along with a reader and writer type to read from and write to the data
  /// array. Each edge in the communication graph gets one buffer which can be
  /// used for transferring arbitrary data via serialization.
  struct buffer {
    /// An input stream for a buffer.
    struct reader {
      // Use to select a type to read from context.
      struct convert {
        reader * r;

        template<class T>
        operator T() const {
          return r->get<T>();
        }
      };

      const buffer * b;
      const std::byte * p = b->data.data();
      std::size_t i = 0;

      explicit operator bool() const { // false if at end
        return i < b->len;
      }
      template<class T>
      T get() {
        ++i;
        return util::serial::scan(p).get<T>();
      }
      convert operator()() {
        return {this};
      }
    };
    /// An output stream for a buffer.
    struct writer {
      explicit writer(buffer & b) : b(&b) {
        b.len = 0;
      }
      writer(writer &&) = default; // actually a copy, but don't do it casually

      buffer & get_buffer() const {
        return *b;
      }
      template<class T>
      [[nodiscard]] bool operator()(const T & t) { // false if full
        const bool ret = static_cast<std::size_t>(p - b->data.data()) +
                           util::serial::size(t) <=
                         size;
        if(ret) {
          util::serial::emit{p}(t);
          ++b->len;
        }
        return ret;
      }

    private:
      buffer * b;
      std::byte * p = b->data.data();
    };

    // Provided for convenience in transferring multiple objects in data:
    std::size_t off, len; // off ignored by stream helpers
    static constexpr std::size_t page = 1 << 12,
                                 size = page - sizeof off - sizeof len;
    std::array<std::byte, size> data;

    reader read() const & {
      return {this};
    }
    writer write() & {
      return writer(*this);
    }
  };
  static_assert(sizeof(buffer) <= buffer::page,
    "unexpected padding in buffer layout");

protected:
  using Intervals = std::vector<subrow>;
  using Points = std::vector<std::vector<copy_engine::Point>>;

  static void set_dests(exec::cpu s,
    field<data::intervals::Value>::accessor<wo> a,
    const Intervals & v) noexcept {
    assert(a.span().size() == 1);
    const auto i = s.launch().index;
    a.span().front() = data::intervals::make(v[i], i);
  }
  static void set_ptrs(field<copy_engine::Point>::accessor<wo, wo> a,
    const Points & v) noexcept {
    auto & v1 = v[run::context::instance().color()];
    const auto n = v1.size();
    // Our ghosts are always a suffix:
    assert(n <= a.span().size());
    std::copy(v1.begin(), v1.end(), a.span().end() - n);
  }
};
template<class P>
using buffers_category = topo::topology<P, buffers_base>;
} // namespace detail
/// \}
} // namespace data

namespace topo {
template<class P>
struct topology<P, data::detail::buffers_base> : data::detail::buffers_base,
                                                 array_category<P> {
  using buffers_base::coloring; // to override that from array_category

  topology(scheduler & s, const coloring & c)
    : topology(s, c, [&c] {
        Points ret(c.size());
        Color i = 0;
        for(auto & s : c) {
          util::id j = 0;
          for(auto & d : s)
            ret[d].push_back(data::copy_engine::point({i, j++}));
          ++i;
        }
        return ret;
      }()) {}

  /// Low indices are send buffers, in the order specified in the graph;
  /// higher indices are receive buffers, in order of sending color.
  auto operator*() {
    return field(*this);
  }

  /*!
   This method is used to invoke the sending and receiving of data.
   @tparam F Function object, executing F initializes and loads the send
   buffers. The signature of F should include buffers::Start accessor as the
             last argument.
   @tparam G Function object, executing G accesses the receiving buffers, reads
             from them, refills them if necessary, and continues till there is
             no data to be receive. The signature of G should have
   buffers::Transfer accessor as the last argument. G should have an "int"
   return indicating whether there is still data to be read.
   @tparam AA Variadic list of parameters for arguments to be passed to the
   method. This list of arguments would consist of the field references to the
              data fields to be communicated.

   F and G can have different parameters but are invoked with the same
   arguments.
   \sa \c mutator::maybe_reserve
  */
  template<auto & F, auto & G, class... AA>
  void xfer(scheduler & s, AA &&... aa) {
    s.execute<F>(aa..., **this);
    while(s.reduce<G, exec::fold::max>(aa..., **this).get())
      ;
  }

  // Data is actually moved by ordinary ghost copies for buffer accessors:
  template<class R>
  [[nodiscard]] const data::copy_plan * ghost_copy(scheduler &, const R &) {
    return &cp;
  }

  static inline const flecsi::field<buffer>::definition<P> field;

private:
  /*!
   This constructor takes two different representations of the same
   communication graph.
   @param c The global communication graph
   @param recv It has the actual source coordinates (color and source-local
   index) for each buffer to be received.
  */
  topology(scheduler & s, const coloring & c, const Points & recv)
    : array_category<P>(s,
        [&] {
          array_base::coloring ret;
          ret.reserve(c.size());
          auto * p = recv.data();
          for(auto & s : c)
            ret.push_back(s.size() + p++->size());
          return ret;
        }()),
      cp(
        s,
        *this,
        data::copy_plan::Sizes(c.size(), 1),
        [&](auto f) {
          Intervals ret;
          ret.reserve(c.size());
          auto * p = recv.data();
          for(auto & s : c)
            ret.push_back({s.size(), s.size() + p++->size()});
          s.execute<set_dests>(exec::on, f, ret);
        },
        [&](auto f) { s.execute<set_ptrs>(f, recv); }) {}

  data::copy_plan cp;
};
template<>
struct detail::base<data::detail::buffers_category> {
  using type = data::detail::buffers_base;
};
} // namespace topo

namespace data {
/// \addtogroup topology-data
/// \{

/*!
 The buffers type provides an interface for dynamic amounts of data.
 This subtopology type also provides conveniences for transfer tasks.
*/
struct buffers : topo::specialization<detail::buffers_category, buffers> {
  using Buffer = base::buffer;

  /// Alias Start is used to provide accessor to the sending buffers. It should
  /// be part of the signature of the two function objects (F, G) needed by the
  /// topoogy::xfer method.
  using Start = field<Buffer>::accessor<wo, na>;
  /// Alias Transfer is used to provide accessor to the receiving buffers. It
  /// should be part of the signature of the two function objects (F, G) needed
  /// by the topology::xfer method. Since copy_plan
  /// supports only copies between parts of the same logical region, we can't
  /// use WRITE_DISCARD for the send buffer.  We therefore use rw for it so that
  /// transfer functions can use it to resume large jobs.
  using Transfer = field<Buffer>::accessor<rw, ro>;

  template<index_space>
  static constexpr PrivilegeCount privilege_count = 2;

  /// Utility to transfer the contents of ragged rows via buffers.
  /// Type ragged is used to create actual buffers for setting up
  /// the data to be sent. It includes setting up buffers for both
  /// send and receive data.
  /// Each iteration should start sending data from the beginning:
  /// \c operator() will ignore data that has already been sent.
  struct ragged {
    /*!
      Prepare an object for writing.

      \param b send buffer (for destination color)
      \param first whether this is the first round of communication
    */
    explicit ragged(Buffer & b, bool first = false)
      : skip(first ? b.off = 0 : b.off), w(b) {}

    /*! Operator to communicate field data

     \param rag accessor or mutator for the ragged field to be communicated
     \param sent set whenever any data is sent, indicating that another
       iteration of \c topology::xfer is required to receive it

     \return boolean indicating that row data can be fitted in the buffer.
    */
    template<class R>
    [[nodiscard]] bool operator()(const R & rag, util::id i, bool & sent) {
      const auto full = [&] {
        flog_assert(sent, "no data fits");
        return false;
      };
      const auto row = rag[i];
      const util::id n = row.size();
      if(skip > n)
        skip -= n + 1;
      else {
        auto & b = w.get_buffer();
        // Each row's record comprises the number of elements remaining to
        // write in it and then as many of those as fit.  The first row is
        // prefixed with the number of complete rows sent and a flag to
        // indicate a further partial row.  (Rarely, the same row is sent more
        // than once, so its index would be insufficient to synchronize.)
        if(!b.len && !(w(rows) && w(!!skip)))
          return full();
        if(skip)
          --skip, --b.off;
        if(!w(n - skip))
          return full();
        ++b.off;
        for(auto s = std::exchange(skip, 0); s < n; ++s)
          if(w(row[s])) {
            ++b.off;
            sent = true;
          }
          else
            return full();
      }
      ++rows;
      return true;
    }

    /*! The method to read received data.
      An appropriate subrange of \a ghost is used on each call.

       @param rag The mutator to the ragged field
       @param b The buffer where the data is received
       \param ghost range of local (ghost) indices
    */
    template<class M, class R>
    static void read(const M & rag, const Buffer & b, R && ghost) {
      Buffer::reader r{&b};
      if(!r) // resumption information exists only if any rows were sent
        return;
      const auto e = ghost.end();
      auto g = std::next(ghost.begin(), r.get<decltype(rows)>());
      bool resume = r();
      for(; g != e; ++g) {
        const auto row = rag[*g];
        if(!r)
          break; // in case the write stopped mid-record
        if(resume)
          resume = false;
        else
          row.clear();
        util::id n = r();
        while(r && n--) {
          flog_assert(
            row.size() < row.max_size(), "ghost row exceeds reserved capacity");
          row.push_back(r());
        }
      }
      flog_assert(!r, "too many ghost rows");
    }

  private:
    // We simply count elements sent, since many ghost visitors will be
    // sequential anyway.  To avoid ambiguity for empty rows, we also count
    // the size of a row as an element.
    util::id rows = 0, skip;
    Buffer::writer w;
  };
};
/// \}
} // namespace data
} // namespace flecsi
/// \endcond

#endif
