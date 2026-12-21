#include <derivs.hxx>
#include <loop_device.hxx>
#include <simd.hxx>

#include <cctk.h>
#include <cctk_Arguments.h>
#include <cctk_Parameters.h>

#ifdef __CUDACC__
#include <nvtx3/nvToolsExt.h>
#endif

#include <array>
#include <tuple>

namespace Z4cow {
using namespace Arith;
using namespace Loop;
using std::array;
using std::tuple_size_v;

// Gammal_abc
template <typename T, int D>
ARITH_INLINE ARITH_DEVICE ARITH_HOST constexpr vec<smat<T, D>, D>
calc_gammal(const smat<vec<T, D>, D> &dg) {
  return vec<smat<T, D>, D>([&](int a) ARITH_INLINE {
    return smat<T, D>([&](int b, int c) ARITH_INLINE {
      return (dg(a, b)(c) + dg(a, c)(b) - dg(b, c)(a)) / 2;
    });
  });
}

// Gamma^a_bc
template <typename T, int D>
ARITH_INLINE ARITH_DEVICE ARITH_HOST constexpr vec<smat<T, D>, D>
calc_gamma(const smat<T, D> &gu, const vec<smat<T, D>, D> &Gammal) {
  return vec<smat<T, D>, D>([&](int a) ARITH_INLINE {
    return smat<T, D>([&](int b, int c) ARITH_INLINE {
      return sum<D>([&](int x)
                        ARITH_INLINE { return gu(a, x) * Gammal(x)(b, c); });
    });
  });
}

// The derivative order is a template parameter of the loop. A host function
// pointer cannot be called inside a CUDA kernel, so the kernel calls
// Derivs::calc_deriv<ORDER> directly; Z4cow_Initial2 selects ORDER with a
// switch on deriv_order.
template <int ORDER>
void Z4cow_Initial2_loop(const GridDescBaseDevice &grid,
                         const GF3D2layout &layout1,
                         const smat<GF3D2<const CCTK_REAL>, 3> &gf_gammat1,
                         const vec<GF3D2<CCTK_REAL>, 3> &gf_Gamt1,
                         const vect<CCTK_REAL, 3> &dx) {
  typedef simd<CCTK_REAL> vreal;
  typedef simdl<CCTK_REAL> vbool;
  constexpr size_t vsize = tuple_size_v<vreal>;

  grid.loop_int_device<0, 0, 0, vsize>(
      grid.nghostzones, [=] ARITH_DEVICE(const PointDesc &p) ARITH_INLINE {
        const vbool mask = mask_for_loop_tail<vbool>(p.i, p.imax);
        const GF3D2index index1(layout1, p.I);

        // Load
        const smat<vreal, 3> gammat = gf_gammat1(mask, index1);

        // Calculate Z4c variables (only Gamt)
        const smat<vreal, 3> gammatu = calc_inv(gammat, vreal(1));

        const smat<vec<vreal, 3>, 3> dgammat([&](int a, int b) {
          return Derivs::calc_deriv<ORDER>(gf_gammat1(a, b), mask, p.I, dx);
        });

        const vec<smat<vreal, 3>, 3> Gammatl = calc_gammal(dgammat);
        const vec<smat<vreal, 3>, 3> Gammat = calc_gamma(gammatu, Gammatl);
        const vec<vreal, 3> Gamt([&](int a) ARITH_INLINE {
          return sum_symm<3>([&](int x, int y) ARITH_INLINE {
            return gammatu(x, y) * Gammat(a)(x, y);
          });
        });

        // Store
        gf_Gamt1.store(mask, index1, Gamt);
      });
}

extern "C" void Z4cow_Initial2(CCTK_ARGUMENTS) {
  DECLARE_CCTK_ARGUMENTSX_Z4cow_Initial2;
  DECLARE_CCTK_PARAMETERS;

  const vect<CCTK_REAL, 3> dx{
      CCTK_DELTA_SPACE(0),
      CCTK_DELTA_SPACE(1),
      CCTK_DELTA_SPACE(2),
  };

  const array<int, dim> indextype = {0, 0, 0};
  const GF3D2layout layout1(cctkGH, indextype);

  // Input grid functions
  const smat<GF3D2<const CCTK_REAL>, 3> gf_gammat1{
      gammatxx, gammatxy, gammatxz, gammatyy, gammatyz, gammatzz};

  // Output grid functions
  const vec<GF3D2<CCTK_REAL>, 3> gf_Gamt1{Gamtx, Gamty, Gamtz};

#ifdef __CUDACC__
  const nvtxRangeId_t range = nvtxRangeStartA("Z4cow_Initial2::initial2");
#endif
  switch (deriv_order) {
  case 2:
    Z4cow_Initial2_loop<2>(grid, layout1, gf_gammat1, gf_Gamt1, dx);
    break;
  case 4:
    Z4cow_Initial2_loop<4>(grid, layout1, gf_gammat1, gf_Gamt1, dx);
    break;
  case 6:
    Z4cow_Initial2_loop<6>(grid, layout1, gf_gammat1, gf_Gamt1, dx);
    break;
  case 8:
    Z4cow_Initial2_loop<8>(grid, layout1, gf_gammat1, gf_Gamt1, dx);
    break;
  default:
    assert(0);
  }
#ifdef __CUDACC__
  nvtxRangeEnd(range);
#endif
}

} // namespace Z4cow
