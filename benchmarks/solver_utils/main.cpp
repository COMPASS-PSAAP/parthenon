//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

// This file was made in part with generative AI.

// Times the solver vector utilities AddFieldsAndStore, CopyData, and SetToZero on one
// scalar field of real MeshData, at each chunk size in <solver_utils>/chunk_sizes (0 for
// one team per block, the behavior before chunking), against two loops that exist only
// here: a flat par_for over (b, k, j, i) and a Kokkos::RangePolicy over the same memory,
// the bandwidth ceiling. Times MGSolver::Jacobi at each chunk size as well. The mesh
// comes from the input file and the command line, e.g.
//   solver-utils-benchmark -i solver_utils.pin parthenon/mesh/nx1=1024 \
//     parthenon/meshblock/nx1=256
// Prints one CSV row per utility, variant, and chunk size.

#include <algorithm>
#include <climits>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <parthenon/package.hpp>

#include "parthenon_manager.hpp"
#include "solvers/mg_solver.hpp"
#include "solvers/solver_utils.hpp"

namespace {
using namespace parthenon;
namespace utils = solvers::utils;

struct x : public variable_names::base_t<false> {
  template <class... Ts>
  KOKKOS_INLINE_FUNCTION x(Ts &&...args)
      : variable_names::base_t<false>(std::forward<Ts>(args)...) {}
  static std::string name() { return "x"; }
};
using TL = TypeList<x>;

// Just enough of an equations type to construct an MGSolver and call its Jacobi kernel
struct JacobiEquations {
  using IndependentVars = TL;
  using md_t = std::shared_ptr<MeshData<Real>>;
  TaskID Ax(TaskList &, TaskID dependence, md_t &, md_t &, md_t &) { return dependence; }
  TaskStatus SetDiagonal(md_t &, md_t &) { return TaskStatus::complete; }
};

struct Pointers {
  Real *a, *b, *out;
};

// Fills x in a container with a pattern that depends on the seed
void Fill(MeshData<Real> *md, const Real seed) {
  static auto desc = MakePackDescriptor<x>(md);
  auto pack = desc.GetPack(md);
  const IndexRange ib = md->GetBoundsI(IndexDomain::entire);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::entire);
  const IndexRange kb = md->GetBoundsK(IndexDomain::entire);
  par_for(
      DEFAULT_LOOP_PATTERN, "Fill", DevExecSpace(), 0, pack.GetNBlocks() - 1, kb.s, kb.e,
      jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        pack(b, x(), k, j, i) = seed + b + 1.0e-3 * k + 1.0e-6 * j + 1.0e-9 * i;
      });
}

// Sum of x over the entire domain, to check that every variant writes the same values
Real Sum(MeshData<Real> *md) {
  static auto desc = MakePackDescriptor<x>(md);
  auto pack = desc.GetPack(md);
  const IndexRange ib = md->GetBoundsI(IndexDomain::entire);
  const IndexRange jb = md->GetBoundsJ(IndexDomain::entire);
  const IndexRange kb = md->GetBoundsK(IndexDomain::entire);
  Real sum = 0.0;
  par_reduce(
      loop_pattern_mdrange_tag, "Sum", DevExecSpace(), 0, pack.GetNBlocks() - 1, kb.s,
      kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i, Real &lsum) {
        lsum += pack(b, x(), k, j, i);
      },
      Kokkos::Sum<Real>(sum));
  return sum;
}

// The comparison loops, which exist only in this benchmark. Each is a named function
// because nvcc rejects a device lambda defined inside another lambda
void FlatAddFieldsAndStore(MeshData<Real> *md_a, MeshData<Real> *md_b,
                           MeshData<Real> *md_out, const Real alpha) {
  static auto desc = MakePackDescriptor<x>(md_a);
  auto pa = desc.GetPack(md_a);
  auto pb = desc.GetPack(md_b);
  auto po = desc.GetPack(md_out);
  const IndexRange ib = md_a->GetBoundsI(IndexDomain::entire);
  const IndexRange jb = md_a->GetBoundsJ(IndexDomain::entire);
  const IndexRange kb = md_a->GetBoundsK(IndexDomain::entire);
  par_for(
      DEFAULT_LOOP_PATTERN, "FlatAddFieldsAndStore", DevExecSpace(), 0,
      pa.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        po(b, 0, k, j, i) = pa(b, 0, k, j, i) + alpha * pb(b, 0, k, j, i);
      });
}

void FlatCopyData(MeshData<Real> *md_a, MeshData<Real> *md_out) {
  static auto desc = MakePackDescriptor<x>(md_a);
  auto pa = desc.GetPack(md_a);
  auto po = desc.GetPack(md_out);
  const IndexRange ib = md_a->GetBoundsI(IndexDomain::entire);
  const IndexRange jb = md_a->GetBoundsJ(IndexDomain::entire);
  const IndexRange kb = md_a->GetBoundsK(IndexDomain::entire);
  par_for(
      DEFAULT_LOOP_PATTERN, "FlatCopyData", DevExecSpace(), 0, pa.GetNBlocks() - 1, kb.s,
      kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        po(b, 0, k, j, i) = pa(b, 0, k, j, i);
      });
}

void FlatSetToZero(MeshData<Real> *md_out) {
  static auto desc = MakePackDescriptor<x>(md_out);
  auto po = desc.GetPack(md_out);
  const IndexRange ib = md_out->GetBoundsI(IndexDomain::interior);
  const IndexRange jb = md_out->GetBoundsJ(IndexDomain::interior);
  const IndexRange kb = md_out->GetBoundsK(IndexDomain::interior);
  par_for(
      DEFAULT_LOOP_PATTERN, "FlatSetToZero", DevExecSpace(), 0, po.GetNBlocks() - 1, kb.s,
      kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        po(b, 0, k, j, i) = 0.0;
      });
}

// out = a + alpha * b over n cells per block, alpha = 0 and no b for a copy
void RangeAddOrCopy(const Kokkos::View<Pointers *> &ptrs, const int n, const Real alpha,
                    const bool copy) {
  Kokkos::parallel_for(
      copy ? "RangeCopyData" : "RangeAddFieldsAndStore",
      Kokkos::RangePolicy<>(DevExecSpace(), 0, ptrs.extent_int(0) * n),
      KOKKOS_LAMBDA(const int m) {
        const auto &p = ptrs(m / n);
        const int i = m % n;
        p.out[i] = copy ? p.a[i] : p.a[i] + alpha * p.b[i];
      });
}

// Zeroes the interior of each block's out, whose entire domain is nj by ni cells per k
void RangeSetToZero(const Kokkos::View<Pointers *> &ptrs, const IndexRange ib,
                    const IndexRange jb, const IndexRange kb, const int nj,
                    const int ni) {
  const int ni_int = ib.e - ib.s + 1, nj_int = jb.e - jb.s + 1;
  const int n = (kb.e - kb.s + 1) * nj_int * ni_int;
  Kokkos::parallel_for(
      "RangeSetToZero", Kokkos::RangePolicy<>(DevExecSpace(), 0, ptrs.extent_int(0) * n),
      KOKKOS_LAMBDA(const int m) {
        const int r = m % n;
        const int k = kb.s + r / (nj_int * ni_int);
        const int j = jb.s + (r / ni_int) % nj_int;
        const int i = ib.s + r % ni_int;
        ptrs(m / n).out[(k * nj + j) * ni + i] = 0.0;
      });
}
} // namespace

int main(int argc, char *argv[]) {
  ParthenonManager pman;
  pman.app_input->ProcessPackages = [](std::unique_ptr<ParameterInput> &pin) {
    Packages_t packages;
    auto pkg = std::make_shared<StateDescriptor>("solver_utils_benchmark");
    pkg->AddField<x>(Metadata({Metadata::Cell, Metadata::Independent}));
    packages.Add(pkg);
    return packages;
  };
  auto manager_status = pman.ParthenonInitEnv(argc, argv);
  if (manager_status == ParthenonStatus::complete) {
    pman.ParthenonFinalize();
    return 0;
  }
  if (manager_status == ParthenonStatus::error) {
    pman.ParthenonFinalize();
    return 1;
  }
  pman.ParthenonInitPackagesAndMesh();
  {
    Mesh *pmesh = pman.pmesh.get();
    ParameterInput *pin = pman.pinput.get();
    const int nwarmup = pin->GetOrAddInteger("solver_utils", "nwarmup", 5);
    const int ncalls = pin->GetOrAddInteger("solver_utils", "ncalls", 50);
    const int nrepeat = pin->GetOrAddInteger("solver_utils", "nrepeat", 5);
    const auto chunk_sizes = pin->GetOrAddVector<int>(
        "solver_utils", "chunk_sizes", {0, 512, 1024, 2048, 4096, 8192, 16384, 65536});
    const int default_chunk = utils::GetVectorChunkSize();

    auto &md_a = pmesh->mesh_data.GetOrAdd("base", 0);
    auto &md_b = pmesh->mesh_data.Add("b", md_a);
    auto &md_out = pmesh->mesh_data.Add("out", md_a);
    Fill(md_a.get(), 1.0);
    Fill(md_b.get(), 2.0);

    const int nblocks = md_a->NumBlocks();
    const IndexRange ib = md_a->GetBoundsI(IndexDomain::entire);
    const IndexRange jb = md_a->GetBoundsJ(IndexDomain::entire);
    const IndexRange kb = md_a->GetBoundsK(IndexDomain::entire);
    const IndexRange ibi = md_a->GetBoundsI(IndexDomain::interior);
    const IndexRange jbi = md_a->GetBoundsJ(IndexDomain::interior);
    const IndexRange kbi = md_a->GetBoundsK(IndexDomain::interior);
    const int ni = ib.e - ib.s + 1, nj = jb.e - jb.s + 1;
    const int nentire = (kb.e - kb.s + 1) * nj * ni;
    const int ni_int = ibi.e - ibi.s + 1, nj_int = jbi.e - jbi.s + 1;
    const int ninterior = (kbi.e - kbi.s + 1) * nj_int * ni_int;
    // Jacobi's points per plane, from the first interior cell to the last
    const int nplane = (nj_int - 1) * ni + ni_int;

    // Each block's x in the three containers, for the RangePolicy loops
    Kokkos::View<Pointers *> ptrs("ptrs", nblocks);
    auto ptrs_h = Kokkos::create_mirror_view(ptrs);
    for (int b = 0; b < nblocks; ++b) {
      auto p = [&](auto &md) { return md->GetBlockData(b)->Get("x").data.data(); };
      ptrs_h(b) = Pointers{p(md_a), p(md_b), p(md_out)};
    }
    Kokkos::deep_copy(ptrs, ptrs_h);

    const Real alpha = 0.5;
    // A utility's variants: name, bytes moved per call, and the call for a chunk size
    struct Variant {
      std::string util, variant;
      int chunk;
      double bytes;
      std::function<void()> call;
    };
    std::vector<Variant> variants;
    const double add_bytes = 3.0 * sizeof(Real) * nblocks * nentire;
    const double copy_bytes = 2.0 * sizeof(Real) * nblocks * nentire;
    const double zero_bytes = 1.0 * sizeof(Real) * nblocks * ninterior;
    for (const int c : chunk_sizes) {
      variants.push_back({"AddFieldsAndStore", "chunked", c, add_bytes, [&]() {
                            utils::AddFieldsAndStore<TL>(md_a, md_b, md_out, 1.0, alpha);
                          }});
    }
    variants.push_back(
        {"AddFieldsAndStore", "flat", -1, add_bytes,
         [&]() { FlatAddFieldsAndStore(md_a.get(), md_b.get(), md_out.get(), alpha); }});
    variants.push_back({"AddFieldsAndStore", "range", -1, add_bytes,
                        [&]() { RangeAddOrCopy(ptrs, nentire, alpha, false); }});
    for (const int c : chunk_sizes) {
      variants.push_back({"CopyData", "chunked", c, copy_bytes,
                          [&]() { utils::CopyData<TL>(md_a, md_out); }});
    }
    variants.push_back({"CopyData", "flat", -1, copy_bytes,
                        [&]() { FlatCopyData(md_a.get(), md_out.get()); }});
    variants.push_back({"CopyData", "range", -1, copy_bytes,
                        [&]() { RangeAddOrCopy(ptrs, nentire, 0.0, true); }});
    for (const int c : chunk_sizes) {
      variants.push_back({"SetToZero", "chunked", c, zero_bytes,
                          [&]() { utils::SetToZero<TL>(md_out); }});
    }
    variants.push_back(
        {"SetToZero", "flat", -1, zero_bytes, [&]() { FlatSetToZero(md_out.get()); }});
    variants.push_back({"SetToZero", "range", -1, zero_bytes,
                        [&]() { RangeSetToZero(ptrs, ibi, jbi, kbi, nj, ni); }});
    // Jacobi reads four fields and writes one; here the right-hand side doubles as the
    // diagonal and b as the old iterate
    solvers::MGSolver<JacobiEquations> mg("base", "b", "base", solvers::MGParams());
    const double jacobi_bytes =
        5.0 * sizeof(Real) * nblocks * (kbi.e - kbi.s + 1) * nplane;
    for (const int c : chunk_sizes) {
      variants.push_back({"Jacobi", "chunked", c, jacobi_bytes,
                          [&]() { mg.Jacobi(md_a, md_b, md_a, md_b, md_out, 0.8); }});
    }

    if (Globals::my_rank == 0) {
      std::printf("# default chunk size %d\n", default_chunk);
      std::printf("# ndim,nx1,nx2,nx3,mb_nx1,mb_nx2,mb_nx3,nghost,nblocks,util,variant,"
                  "chunk,teams,bytes_per_call,us_median,us_min,GBps_median,check\n");
    }
    std::string util;
    Real reference = 0.0;
    for (auto &v : variants) {
      utils::SetVectorChunkSize(v.chunk > 0 ? v.chunk : INT_MAX);
      Fill(md_out.get(), 3.0);
      for (int n = 0; n < nwarmup; ++n)
        v.call();
      Kokkos::fence();
      std::vector<double> per_call;
      for (int r = 0; r < nrepeat; ++r) {
        Kokkos::Timer timer;
        for (int n = 0; n < ncalls; ++n)
          v.call();
        Kokkos::fence();
        per_call.push_back(timer.seconds() / ncalls);
      }
      std::sort(per_call.begin(), per_call.end());
      const double median = per_call[per_call.size() / 2];
      // The first variant of each utility, one team per block when chunk_sizes starts
      // with 0, is the reference the others must match
      const Real sum = Sum(md_out.get());
      if (v.util != util) {
        util = v.util;
        reference = sum;
      }
      int teams = -1;
      if (v.variant == "chunked") {
        const int zero_cells = std::min(utils::GetVectorChunkSize(), INT_MAX / 4) * 4;
        teams =
            v.util == "SetToZero"
                ? nblocks *
                      utils::VectorChunks(ninterior / ni_int, ni_int, zero_cells).number
            : v.util == "Jacobi"
                ? nblocks * (kbi.e - kbi.s + 1) * utils::VectorChunks(nplane).number
                : nblocks * utils::VectorChunks(nentire).number;
      }
      if (Globals::my_rank == 0) {
        std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%s,%s,%d,%.0f,%.3f,%.3f,%.2f,%s\n",
                    pmesh->ndim, pmesh->mesh_size.nx(X1DIR), pmesh->mesh_size.nx(X2DIR),
                    pmesh->mesh_size.nx(X3DIR), ibi.e - ibi.s + 1, jbi.e - jbi.s + 1,
                    kbi.e - kbi.s + 1, Globals::nghost, nblocks, v.util.c_str(),
                    v.variant.c_str(),
                    v.chunk < 0    ? "-"
                    : v.chunk == 0 ? "whole"
                                   : std::to_string(v.chunk).c_str(),
                    teams, v.bytes, 1e6 * median, 1e6 * per_call.front(),
                    v.bytes / median / 1e9, sum == reference ? "ok" : "MISMATCH");
      }
    }
  }
  pman.ParthenonFinalize();
  return 0;
}
