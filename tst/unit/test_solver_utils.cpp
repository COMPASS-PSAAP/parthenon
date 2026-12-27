//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

// This file was made in part with generative AI.

#include <climits>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch.hpp>

#include "application_input.hpp"
#include "interface/mesh_data.hpp"
#include "interface/packages.hpp"
#include "interface/state_descriptor.hpp"
#include "mesh/mesh.hpp"
#include "pack/sparse_pack/make_pack_descriptor.hpp"
#include "pack/sparse_pack/sparse_pack.hpp"
#include "parameter_input.hpp"
#include "solvers/mg_solver.hpp"
#include "solvers/solver_utils.hpp"
#include "utils/robust.hpp"

namespace {

using parthenon::IndexDomain;
using parthenon::Mesh;
using parthenon::MeshBlock;
using parthenon::MeshData;
using parthenon::Metadata;
using parthenon::Real;
using parthenon::StateDescriptor;
using parthenon::TypeList;
namespace utils = parthenon::solvers::utils;

#define SOLVER_UTILS_TEST_VARIABLE(varname, ...)                                         \
  struct varname : public parthenon::variable_names::base_t<false, ##__VA_ARGS__> {      \
    template <class... Ts>                                                               \
    KOKKOS_INLINE_FUNCTION varname(Ts &&...args)                                         \
        : parthenon::variable_names::base_t<false, ##__VA_ARGS__>(                       \
              std::forward<Ts>(args)...) {}                                              \
    static std::string name() { return #varname; }                                       \
  }

// Three-component fields for the between_fields utilities
SOLVER_UTILS_TEST_VARIABLE(fa, 3);
SOLVER_UTILS_TEST_VARIABLE(fb, 3);
SOLVER_UTILS_TEST_VARIABLE(fc, 3);
// A scalar, a vector, and a sparse scalar for the utilities between containers, so the
// number of variables in a pack differs between blocks where the sparse field is not
// allocated
SOLVER_UTILS_TEST_VARIABLE(u);
SOLVER_UTILS_TEST_VARIABLE(w, 3);
struct s_0 : public parthenon::variable_names::base_t<false> {
  template <class... Ts>
  KOKKOS_INLINE_FUNCTION s_0(Ts &&...args)
      : parthenon::variable_names::base_t<false>(std::forward<Ts>(args)...) {}
  static std::string name() { return "s_0"; }
};
using TL = TypeList<u, w, s_0>;

// Just enough of an equations type to construct an MGSolver and call its Jacobi kernel
struct JacobiEquations {
  using IndependentVars = TL;
  using md_t = std::shared_ptr<MeshData<Real>>;
  parthenon::TaskID Ax(parthenon::TaskList &, parthenon::TaskID dependence, md_t &,
                       md_t &, md_t &) {
    return dependence;
  }
  parthenon::TaskStatus SetDiagonal(md_t &, md_t &) {
    return parthenon::TaskStatus::complete;
  }
};

const std::vector<std::string> kBetween{"fa", "fb", "fc"};
const std::vector<std::string> kAcross{"u", "w", "s_0"};

std::shared_ptr<Mesh> MakeMesh(const std::array<int, 3> &nx, const std::array<int, 3> &nb,
                               parthenon::ApplicationInput *app_in,
                               parthenon::Packages_t &packages,
                               std::shared_ptr<parthenon::ParameterInput> &pin) {
  std::stringstream is;
  is << "<parthenon/mesh>\n";
  for (int d = 0; d < 3; ++d) {
    const int n = d + 1;
    is << "nx" << n << " = " << nx[d] << "\n";
    is << "x" << n << "min = 0.0\nx" << n << "max = 1.0\n";
    is << "ix" << n << "_bc = outflow\nox" << n << "_bc = outflow\n";
  }
  is << "<parthenon/meshblock>\n";
  for (int d = 0; d < 3; ++d)
    is << "nx" << d + 1 << " = " << nb[d] << "\n";
  pin = std::make_shared<parthenon::ParameterInput>();
  pin->LoadFromStream(is);
  return std::make_shared<Mesh>(pin.get(), app_in, packages, 0);
}

// An integer-valued pattern, so every sum the utilities form is exact and the expected
// values below are the only correct bytes
KOKKOS_INLINE_FUNCTION Real Value(int seed, int b, int c, int k, int j, int i) {
  return 1 + i + 17 * (j + 17 * (k + 17 * (c + 4 * (b + 8 * seed))));
}

auto HostView(MeshBlock *pmb, const std::string &stage, const std::string &field) {
  auto var = pmb->meshblock_data.Get(stage)->GetVarPtr(field);
  return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), var->data.Get<4>());
}

void Fill(Mesh *pmesh, const std::string &stage, const std::string &field, int seed) {
  for (auto &pmb : pmesh->block_list) {
    if (!pmb->IsAllocated(field)) continue;
    auto var = pmb->meshblock_data.Get(stage)->GetVarPtr(field);
    auto dev = var->data.Get<4>();
    auto h = Kokkos::create_mirror_view(Kokkos::HostSpace(), dev);
    const int b = pmb->gid;
    for (int c = 0; c < h.extent_int(0); ++c)
      for (int k = 0; k < h.extent_int(1); ++k)
        for (int j = 0; j < h.extent_int(2); ++j)
          for (int i = 0; i < h.extent_int(3); ++i)
            h(c, k, j, i) = Value(seed, b, c, k, j, i);
    Kokkos::deep_copy(dev, h);
  }
}

// Counts cells of a field whose value differs from expected(b, c, k, j, i, interior)
template <class F>
int CountWrong(Mesh *pmesh, const std::string &stage, const std::string &field,
               const F &expected) {
  int nwrong = 0;
  for (auto &pmb : pmesh->block_list) {
    if (!pmb->IsAllocated(field)) continue;
    auto h = HostView(pmb.get(), stage, field);
    const auto &cb = pmb->cellbounds;
    const auto ib = cb.GetBoundsI(IndexDomain::interior);
    const auto jb = cb.GetBoundsJ(IndexDomain::interior);
    const auto kb = cb.GetBoundsK(IndexDomain::interior);
    for (int c = 0; c < h.extent_int(0); ++c)
      for (int k = 0; k < h.extent_int(1); ++k)
        for (int j = 0; j < h.extent_int(2); ++j)
          for (int i = 0; i < h.extent_int(3); ++i) {
            const bool interior = kb.s <= k && k <= kb.e && jb.s <= j && j <= jb.e &&
                                  ib.s <= i && i <= ib.e;
            if (h(c, k, j, i) != expected(pmb.get(), c, k, j, i, interior)) ++nwrong;
          }
  }
  return nwrong;
}

} // namespace

TEST_CASE("Solver vector utilities give identical results for any chunk size",
          "[solvers][utils][MPI]") {
  struct Layout {
    std::array<int, 3> nx, nb;
  };
  // One 2D block, four 2D blocks, and four 3D blocks; with two ghosts the entire
  // domain holds 120 cells per block in 2D and 512 in 3D
  const Layout layout =
      GENERATE(Layout{{8, 6, 1}, {8, 6, 1}}, Layout{{16, 12, 1}, {8, 6, 1}},
               Layout{{8, 8, 4}, {4, 4, 4}});
  // Chunks of one cell, chunks that do and do not divide a block, one chunk a block,
  // and more than a block
  const int chunk = GENERATE(1, 7, 40, 64, 119, 120, 121, 512, INT_MAX);

  auto app_in = std::make_shared<parthenon::ApplicationInput>();
  parthenon::Packages_t packages;
  auto pkg = std::make_shared<StateDescriptor>("solver_utils_test");
  const Metadata m_vec({Metadata::Cell, Metadata::Independent}, std::vector<int>{3});
  const Metadata m_scalar({Metadata::Cell, Metadata::Independent});
  for (const auto &f : kBetween)
    pkg->AddField(f, m_vec);
  pkg->AddField("u", m_scalar);
  pkg->AddField("w", m_vec);
  pkg->AddSparsePool("s",
                     Metadata({Metadata::Cell, Metadata::Independent, Metadata::Sparse}),
                     std::vector<int>{0});
  packages.Add(pkg);
  std::shared_ptr<parthenon::ParameterInput> pin;
  auto mesh = MakeMesh(layout.nx, layout.nb, app_in.get(), packages, pin);
  Mesh *pmesh = mesh.get();
  // The sparse field only on the first block, when there are several
  pmesh->block_list[0]->AllocateSparse("s_0");
  REQUIRE(pmesh->block_list[0]->IsAllocated("s_0"));
  for (int b = 1; b < pmesh->block_list.size(); ++b)
    REQUIRE(!pmesh->block_list[b]->IsAllocated("s_0"));

  auto &md = pmesh->mesh_data.GetOrAdd("base", 0);
  auto &md_b = pmesh->mesh_data.Add("b", md);
  auto &md_out = pmesh->mesh_data.Add("out", md);
  auto &md_diag = pmesh->mesh_data.Add("diag", md);
  auto &md_new = pmesh->mesh_data.Add("new", md);
  const std::vector<std::string> stages{"base", "b", "out", "diag", "new"};
  auto fill_all = [&]() {
    for (int f = 0; f < kBetween.size(); ++f)
      Fill(pmesh, "base", kBetween[f], f);
    for (int s = 0; s < stages.size(); ++s)
      for (int f = 0; f < kAcross.size(); ++f)
        Fill(pmesh, stages[s], kAcross[f], 3 + 3 * s + f);
  };
  auto seed_of = [&](const std::string &field) {
    for (int f = 0; f < kBetween.size(); ++f)
      if (kBetween[f] == field) return f;
    return -1;
  };
  auto across_seed = [&](const std::string &stage, const std::string &field) {
    int s = 0, f = 0;
    while (stages[s] != stage)
      ++s;
    while (kAcross[f] != field)
      ++f;
    return 3 + 3 * s + f;
  };
  auto unchanged = [&](int seed) {
    return [=](MeshBlock *pmb, int c, int k, int j, int i, bool) {
      return Value(seed, pmb->gid, c, k, j, i);
    };
  };

  const int default_chunk = utils::GetVectorChunkSize();
  utils::SetVectorChunkSize(chunk);
  REQUIRE(utils::GetVectorChunkSize() == chunk);

  SECTION("between_fields::CopyData copies the entire domain of every component") {
    fill_all();
    utils::between_fields::CopyData<fa, fc>(md);
    REQUIRE(CountWrong(pmesh, "base", "fc", unchanged(seed_of("fa"))) == 0);
    REQUIRE(CountWrong(pmesh, "base", "fa", unchanged(seed_of("fa"))) == 0);
    REQUIRE(CountWrong(pmesh, "base", "fb", unchanged(seed_of("fb"))) == 0);
  }

  SECTION("between_fields::AddFieldsAndStore, out of place and in place") {
    fill_all();
    utils::between_fields::AddFieldsAndStore<fa, fb, fc>(md, 2.0, -3.0);
    auto sum = [&](MeshBlock *pmb, int c, int k, int j, int i, bool) {
      return 2.0 * Value(seed_of("fa"), pmb->gid, c, k, j, i) -
             3.0 * Value(seed_of("fb"), pmb->gid, c, k, j, i);
    };
    REQUIRE(CountWrong(pmesh, "base", "fc", sum) == 0);
    REQUIRE(CountWrong(pmesh, "base", "fb", unchanged(seed_of("fb"))) == 0);
    // In place, a chunk written twice would change the result
    utils::between_fields::AddFieldsAndStore<fa, fb, fa>(md, 2.0, -3.0);
    REQUIRE(CountWrong(pmesh, "base", "fa", sum) == 0);
  }

  SECTION("between_fields::AddFieldsAndStoreInteriorSelect skips excluded blocks") {
    fill_all();
    utils::between_fields::AddFieldsAndStoreInteriorSelect<fa, fb, fc>(md, 2.0, -3.0,
                                                                       true);
    auto selected = [&](MeshBlock *pmb, int c, int k, int j, int i, bool) {
      if (pmb->GetNeighbors().size() != 0)
        return Value(seed_of("fc"), pmb->gid, c, k, j, i);
      return 2.0 * Value(seed_of("fa"), pmb->gid, c, k, j, i) -
             3.0 * Value(seed_of("fb"), pmb->gid, c, k, j, i);
    };
    REQUIRE(CountWrong(pmesh, "base", "fc", selected) == 0);
  }

  SECTION("CopyData between containers copies every allocated variable") {
    fill_all();
    utils::CopyData<TL>(md, md_out);
    for (const auto &f : kAcross) {
      REQUIRE(CountWrong(pmesh, "out", f, unchanged(across_seed("base", f))) == 0);
      REQUIRE(CountWrong(pmesh, "base", f, unchanged(across_seed("base", f))) == 0);
    }
  }

  SECTION("AddFieldsAndStore between containers, out of place and in place") {
    fill_all();
    for (const bool select : {false, true}) {
      if (select) {
        fill_all();
        utils::AddFieldsAndStoreInteriorSelect<TL>(md, md_b, md_out, 2.0, -3.0, true);
      } else {
        utils::AddFieldsAndStore<TL>(md, md_b, md_out, 2.0, -3.0);
      }
      for (const auto &f : kAcross) {
        auto sum = [&](MeshBlock *pmb, int c, int k, int j, int i, bool) {
          return 2.0 * Value(across_seed("base", f), pmb->gid, c, k, j, i) -
                 3.0 * Value(across_seed("b", f), pmb->gid, c, k, j, i);
        };
        REQUIRE(CountWrong(pmesh, "out", f, sum) == 0);
        REQUIRE(CountWrong(pmesh, "b", f, unchanged(across_seed("b", f))) == 0);
      }
    }
    utils::AddFieldsAndStore<TL>(md, md_b, md, 2.0, -3.0);
    for (const auto &f : kAcross) {
      auto sum = [&](MeshBlock *pmb, int c, int k, int j, int i, bool) {
        return 2.0 * Value(across_seed("base", f), pmb->gid, c, k, j, i) -
               3.0 * Value(across_seed("b", f), pmb->gid, c, k, j, i);
      };
      REQUIRE(CountWrong(pmesh, "base", f, sum) == 0);
    }
  }

  SECTION("SetToZero zeroes the interior and leaves the ghosts") {
    fill_all();
    utils::SetToZero<TL>(md_out);
    utils::SetToZero<fc>(md);
    for (const auto &f : kAcross) {
      const int seed = across_seed("out", f);
      auto zeroed = [&](MeshBlock *pmb, int c, int k, int j, int i, bool interior) {
        return interior ? 0.0 : Value(seed, pmb->gid, c, k, j, i);
      };
      REQUIRE(CountWrong(pmesh, "out", f, zeroed) == 0);
    }
    auto zeroed = [&](MeshBlock *pmb, int c, int k, int j, int i, bool interior) {
      return interior ? 0.0 : Value(seed_of("fc"), pmb->gid, c, k, j, i);
    };
    REQUIRE(CountWrong(pmesh, "base", "fc", zeroed) == 0);
    REQUIRE(CountWrong(pmesh, "base", "fa", unchanged(seed_of("fa"))) == 0);
  }

  SECTION("MGSolver::Jacobi matches one team per block and the update formula") {
    // Jacobi updates each interior plane from its first interior cell to its last,
    // including the ghost cells between rows, and leaves every other cell alone
    parthenon::solvers::MGSolver<JacobiEquations> mg("base", "out", "base",
                                                     parthenon::solvers::MGParams());
    const Real weight = 0.75;
    auto run = [&](int chunk_size) {
      fill_all();
      utils::SetVectorChunkSize(chunk_size);
      mg.Jacobi(md, md_b, md_diag, md_out, md_new, weight);
      std::vector<decltype(HostView(nullptr, "", ""))> result;
      for (auto &pmb : pmesh->block_list)
        for (const auto &f : kAcross)
          if (pmb->IsAllocated(f)) result.push_back(HostView(pmb.get(), "new", f));
      return result;
    };
    const auto whole = run(INT_MAX);
    const auto chunked = run(chunk);
    REQUIRE(whole.size() == chunked.size());
    int n = 0, nwrong = 0, nunequal = 0;
    for (auto &pmb : pmesh->block_list) {
      const auto &cb = pmb->cellbounds;
      const auto ib = cb.GetBoundsI(IndexDomain::interior);
      const auto jb = cb.GetBoundsJ(IndexDomain::interior);
      const auto kb = cb.GetBoundsK(IndexDomain::interior);
      for (const auto &f : kAcross) {
        if (!pmb->IsAllocated(f)) continue;
        const auto &h = chunked[n];
        const auto &hw = whole[n++];
        const int nx = h.extent_int(3);
        for (int c = 0; c < h.extent_int(0); ++c)
          for (int k = 0; k < h.extent_int(1); ++k)
            for (int j = 0; j < h.extent_int(2); ++j)
              for (int i = 0; i < nx; ++i) {
                auto value = [&](const std::string &stage) {
                  return Value(across_seed(stage, f), pmb->gid, c, k, j, i);
                };
                const bool updated = kb.s <= k && k <= kb.e &&
                                     jb.s * nx + ib.s <= j * nx + i &&
                                     j * nx + i <= jb.e * nx + ib.e;
                const Real xo = value("out"), diag = value("diag");
                const Real expected =
                    updated
                        ? weight * parthenon::robust::ratio(
                                       value("base") - (value("b") - diag * xo), diag) +
                              (1.0 - weight) * xo
                        : value("new");
                if (std::abs(h(c, k, j, i) - expected) > 1e-12 * std::abs(expected))
                  ++nwrong;
                if (h(c, k, j, i) != hw(c, k, j, i)) ++nunequal;
              }
      }
    }
    REQUIRE(nwrong == 0);
    REQUIRE(nunequal == 0);
  }

  utils::SetVectorChunkSize(default_chunk);
}
