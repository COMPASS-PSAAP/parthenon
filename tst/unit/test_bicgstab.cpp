//========================================================================================
// Parthenon performance portable AMR framework
// Copyright(C) 2026 The Parthenon collaboration
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================

// This file was made in part with generative AI.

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
#include "solvers/bicgstab_solver.hpp"
#include "tasks/tasks.hpp"

namespace {

using parthenon::IndexDomain;
using parthenon::MeshData;
using parthenon::Real;
using parthenon::TaskID;
using parthenon::TaskList;
using parthenon::TaskStatus;
using md_t = std::shared_ptr<MeshData<Real>>;

// A two-component field, so that a 2x2 matrix applied in every cell is a linear operator
// with no coupling between cells
struct xv : public parthenon::variable_names::base_t<false, 2> {
  template <class... Ts>
  KOKKOS_INLINE_FUNCTION xv(Ts &&...args)
      : parthenon::variable_names::base_t<false, 2>(std::forward<Ts>(args)...) {}
  static std::string name() { return "xv"; }
};

void ApplyInEveryCell(md_t &md_in, md_t &md_out, const Real m00, const Real m01,
                      const Real m10, const Real m11) {
  static auto desc = parthenon::MakePackDescriptor<xv>(md_in.get());
  auto in = desc.GetPack(md_in.get());
  auto out = desc.GetPack(md_out.get());
  const auto ib = md_in->GetBoundsI(IndexDomain::entire);
  const auto jb = md_in->GetBoundsJ(IndexDomain::entire);
  const auto kb = md_in->GetBoundsK(IndexDomain::entire);
  parthenon::par_for(
      DEFAULT_LOOP_PATTERN, "ApplyInEveryCell", parthenon::DevExecSpace(), 0,
      in.GetNBlocks() - 1, kb.s, kb.e, jb.s, jb.e, ib.s, ib.e,
      KOKKOS_LAMBDA(const int b, const int k, const int j, const int i) {
        const Real a = in(b, xv(0), k, j, i);
        const Real c = in(b, xv(1), k, j, i);
        out(b, xv(0), k, j, i) = m00 * a + m01 * c;
        out(b, xv(1), k, j, i) = m10 * a + m11 * c;
      });
}

// The equations BiCGSTAB solves: the same 2x2 matrix in every cell
struct PointwiseEquations {
  using IndependentVars = parthenon::TypeList<xv>;
  Real m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
  TaskID Ax(TaskList &tl, TaskID dependence, md_t &, md_t &md_in, md_t &md_out) {
    return tl.AddTask(
        dependence, "Ax",
        [](md_t &in, md_t &out, Real a, Real b, Real c, Real d) {
          ApplyInEveryCell(in, out, a, b, c, d);
          return TaskStatus::complete;
        },
        md_in, md_out, m00, m01, m10, m11);
  }
  TaskStatus SetDiagonal(md_t &, md_t &) { return TaskStatus::complete; }
};

struct Result {
  int iterations;
  Real residual;
  std::string breakdown;
  std::vector<Real> u0, u1;
};

// Solves A u = b on an 8x8 mesh of one block, unpreconditioned, from u = 0, with A the
// given matrix in every cell and b = (b0, b1) in every cell
Result Solve(const PointwiseEquations &eqs, const Real b0, const Real b1) {
  std::stringstream is;
  is << "<parthenon/mesh>\nnghost = 2\n";
  for (int d = 1; d <= 3; ++d) {
    is << "nx" << d << " = " << (d < 3 ? 8 : 1) << "\n";
    is << "x" << d << "min = 0.0\nx" << d << "max = 1.0\n";
    is << "ix" << d << "_bc = periodic\nox" << d << "_bc = periodic\n";
  }
  is << "<parthenon/meshblock>\nnx1 = 8\nnx2 = 8\nnx3 = 1\n";
  is << "<bicgstab>\nmax_iterations = 20\nprecondition = false\n";
  auto pin = std::make_shared<parthenon::ParameterInput>();
  pin->LoadFromStream(is);
  auto app_in = std::make_shared<parthenon::ApplicationInput>();
  parthenon::Packages_t packages;
  auto pkg = std::make_shared<parthenon::StateDescriptor>("bicgstab_test");
  pkg->AddField<xv>(
      parthenon::Metadata({parthenon::Metadata::Cell, parthenon::Metadata::Independent},
                          std::vector<int>{2}));
  packages.Add(pkg);
  auto mesh = std::make_shared<parthenon::Mesh>(pin.get(), app_in.get(), packages, 0);
  mesh->Initialize(false, pin.get(), app_in.get());

  parthenon::solvers::BiCGSTABSolver<PointwiseEquations> solver(
      "base", "u", "rhs", pin.get(), "bicgstab", eqs);
  parthenon::TaskCollection tc;
  auto &region = tc.AddRegion(1);
  solver.AddTasks(region[0], TaskID(), 0, mesh.get());

  auto &pmb = mesh->block_list[0];
  auto set = [&](const std::string &stage, Real v0, Real v1) {
    auto dev = pmb->meshblock_data.Get(stage)->Get("xv").data.Get<4>();
    auto h = Kokkos::create_mirror_view(Kokkos::HostSpace(), dev);
    for (int k = 0; k < h.extent_int(1); ++k)
      for (int j = 0; j < h.extent_int(2); ++j)
        for (int i = 0; i < h.extent_int(3); ++i) {
          h(0, k, j, i) = v0;
          h(1, k, j, i) = v1;
        }
    Kokkos::deep_copy(dev, h);
  };
  set("rhs", b0, b1);
  set("u", 0.0, 0.0);
  tc.Execute();

  Result result{solver.GetFinalIterations(),
                solver.GetFinalResidual(),
                solver.GetBreakdown() ? solver.GetBreakdown() : "",
                {},
                {}};
  auto h = Kokkos::create_mirror_view_and_copy(
      Kokkos::HostSpace(), pmb->meshblock_data.Get("u")->Get("xv").data.Get<4>());
  const auto &cb = pmb->cellbounds;
  for (int j = cb.GetBoundsJ(IndexDomain::interior).s;
       j <= cb.GetBoundsJ(IndexDomain::interior).e; ++j)
    for (int i = cb.GetBoundsI(IndexDomain::interior).s;
         i <= cb.GetBoundsI(IndexDomain::interior).e; ++i) {
      result.u0.push_back(h(0, 0, j, i));
      result.u1.push_back(h(1, 0, j, i));
    }
  return result;
}

bool AllEqual(const std::vector<Real> &v, const Real value) {
  for (const Real x : v)
    if (x != value) return false;
  return true;
}

} // namespace

TEST_CASE("BiCGSTAB stops at a breakdown and keeps the last finite iterate",
          "[solvers][bicgstab][MPI]") {
  // Every right-hand side and matrix entry is a small integer, so each dot product below
  // is exact and its zeros are exact zeros
  SECTION("A system it solves still converges") {
    // A = 2 I: the first half-step solves it, s = 0 and so omega = 0
    const auto r = Solve(PointwiseEquations{2.0, 0.0, 0.0, 2.0}, 1.0, 1.0);
    REQUIRE(r.iterations == 1);
    REQUIRE(r.breakdown == "");
    REQUIRE(r.residual == 0.0);
    REQUIRE(AllEqual(r.u0, 0.5));
    REQUIRE(AllEqual(r.u1, 0.5));
  }

  SECTION("(rhat0, v) = 0 in the first iteration") {
    // A rotation: (b, A b) = 0 for every b, so alpha divides by zero at once
    const auto r = Solve(PointwiseEquations{0.0, -1.0, 1.0, 0.0}, 1.0, 1.0);
    REQUIRE(r.iterations == 1);
    REQUIRE(r.breakdown == "(rhat0, v) zero or not finite");
    REQUIRE(r.residual == std::sqrt(2.0));
    REQUIRE(AllEqual(r.u0, 0.0));
    REQUIRE(AllEqual(r.u1, 0.0));
  }

  SECTION("omega = 0 in the first iteration, before convergence") {
    // A = [[1, 1], [1, 0]], b = (1, 0): alpha = 1, s = (0, -1), t = A s = (-1, 0), so
    // (t, s) = 0 and omega = 0 with s nonzero; beta then divides by zero
    const auto r = Solve(PointwiseEquations{1.0, 1.0, 1.0, 0.0}, 1.0, 0.0);
    REQUIRE(r.iterations == 1);
    REQUIRE(r.breakdown == "omega zero");
    REQUIRE(r.residual == 1.0);
    REQUIRE(AllEqual(r.u0, 1.0));
    REQUIRE(AllEqual(r.u1, 0.0));
  }
}
