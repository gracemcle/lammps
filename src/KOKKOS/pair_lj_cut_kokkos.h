/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(lj/cut/kk,PairLJCutKokkos<LMPDeviceType>);
PairStyle(lj/cut/kk/device,PairLJCutKokkos<LMPDeviceType>);
PairStyle(lj/cut/kk/host,PairLJCutKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_PAIR_LJ_CUT_KOKKOS_H
#define LMP_PAIR_LJ_CUT_KOKKOS_H

#include "pair_kokkos.h"
#include "pair_lj_cut.h"
#include "neigh_list_kokkos.h"

namespace LAMMPS_NS {

template<class DeviceType>
class PairLJCutKokkos : public PairLJCut {
 public:
  enum {EnabledNeighFlags=FULL|HALFTHREAD|HALF};
  enum {COUL_FLAG=0};
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  PairLJCutKokkos(class LAMMPS *);
  ~PairLJCutKokkos() override;

  class TuneKokkos* tuner;

  void compute(int, int) override;

  void init_style() override;
  double init_one(int, int) override;

  struct params_lj{
// NOLINTNEXTLINE
    KOKKOS_INLINE_FUNCTION
    params_lj() {cutsq=0,lj1=0;lj2=0;lj3=0;lj4=0;offset=0;};
// NOLINTNEXTLINE
    KOKKOS_INLINE_FUNCTION
    params_lj(int /*i*/) {cutsq=0,lj1=0;lj2=0;lj3=0;lj4=0;offset=0;};
    KK_FLOAT cutsq,lj1,lj2,lj3,lj4,offset;
  };

 protected:
  template<bool STACKPARAMS, class Specialisation>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  KK_FLOAT compute_fpair(const KK_FLOAT& rsq, const int& i, const int&j, const int& itype, const int& jtype) const;

  template<bool STACKPARAMS, class Specialisation>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  KK_FLOAT compute_evdwl(const KK_FLOAT& rsq, const int& i, const int&j, const int& itype, const int& jtype) const;

  template<bool STACKPARAMS, class Specialisation>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  KK_FLOAT compute_ecoul(const KK_FLOAT& /*rsq*/, const int& /*i*/, const int& /*j*/,
                        const int& /*itype*/, const int& /*jtype*/) const { return 0; }

  Kokkos::DualView<params_lj**,Kokkos::LayoutRight,DeviceType> k_params;
  typename Kokkos::DualView<params_lj**,Kokkos::LayoutRight,DeviceType>::t_dev_const_um params;
  params_lj m_params[MAX_TYPES_STACKPARAMS+1][MAX_TYPES_STACKPARAMS+1];  // hardwired to space for 12 atom types
  KK_FLOAT m_cutsq[MAX_TYPES_STACKPARAMS+1][MAX_TYPES_STACKPARAMS+1];
  typename AT::t_kkfloat_1d_3_lr_randomread x;
  typename AT::t_kkfloat_1d_3_lr c_x;
  typename AT::t_kkacc_1d_3 f;
  typename AT::t_int_1d_randomread type;

  DAT::ttransform_kkacc_1d k_eatom;
  DAT::ttransform_kkacc_1d_6 k_vatom;
  typename AT::t_kkacc_1d d_eatom;
  typename AT::t_kkacc_1d_6 d_vatom;

  int newton_pair;
  KK_FLOAT special_lj[4];

  DAT::ttransform_kkfloat_2d k_cutsq;
  typename AT::t_kkfloat_2d d_cutsq;


  int neighflag;
  int nlocal,nall,eflag,vflag;

  // OPTIMIZATION (reduced precision), enabled with LMP_KK_LJ_FLOAT=1:
  // evaluate the per-pair LJ force/energy math (1/r^2, r^-6, polynomial)
  // in FP32 instead of KK_FLOAT. Positions, rsq and force accumulation stay
  // in KK_FLOAT/KK_ACC_FLOAT, so only the per-pair kernel arithmetic is
  // reduced (mixed precision, avoids FP64 division in the inner loop).
  int lj_float_flag;

 public:
  // OPTIMIZATION (memory), enabled with LMP_KK_LJ_MEM=1: when there is only
  // one atom type, the per-neighbor random gather of type[j] (and the
  // dependent cutoff/parameter lookups) is skipped: jtype = itype.
  // Has no effect when ntypes > 1.
  int lj_mem_flag;
  int lj_single_type;   // lj_mem_flag && ntypes == 1, set in compute()

  // OPTIMIZATION (loop unrolling), enabled with LMP_KK_LJ_UNROLL=1: neighbor
  // loops of PairComputeFunctor processed in unrolled chunks of
  // PairKokkosOptTraits<>::unroll neighbors (range and team/vector paths).
  int lj_unroll_flag;

 protected:

  void allocate() override;
  friend struct PairComputeFunctor<PairLJCutKokkos,FULL,true,0>;
  friend struct PairComputeFunctor<PairLJCutKokkos,FULL,true,1>;
  friend struct PairComputeFunctor<PairLJCutKokkos,HALF,true>;
  friend struct PairComputeFunctor<PairLJCutKokkos,HALFTHREAD,true>;
  friend struct PairComputeFunctor<PairLJCutKokkos,FULL,false,0>;
  friend struct PairComputeFunctor<PairLJCutKokkos,FULL,false,1>;
  friend struct PairComputeFunctor<PairLJCutKokkos,HALF,false>;
  friend struct PairComputeFunctor<PairLJCutKokkos,HALFTHREAD,false>;
  friend EV_FLOAT pair_compute_neighlist<PairLJCutKokkos,FULL,0>(PairLJCutKokkos*,NeighListKokkos<DeviceType>*);
  friend EV_FLOAT pair_compute_neighlist<PairLJCutKokkos,FULL,1>(PairLJCutKokkos*,NeighListKokkos<DeviceType>*);
  friend EV_FLOAT pair_compute_neighlist<PairLJCutKokkos,HALF>(PairLJCutKokkos*,NeighListKokkos<DeviceType>*);
  friend EV_FLOAT pair_compute_neighlist<PairLJCutKokkos,HALFTHREAD>(PairLJCutKokkos*,NeighListKokkos<DeviceType>*);
  friend EV_FLOAT pair_compute<PairLJCutKokkos>(PairLJCutKokkos*,NeighListKokkos<DeviceType>*);
  friend void pair_virial_fdotr_compute<PairLJCutKokkos>(PairLJCutKokkos*);
};

// enable the optional PairComputeFunctor optimization hooks for lj/cut/kk
template<class DeviceType>
struct PairKokkosOptTraits<PairLJCutKokkos<DeviceType>> {
  static constexpr bool enabled = true;
  static constexpr int unroll = 4;
};

}

#endif
#endif

