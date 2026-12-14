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

#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(temp/kk,ComputeTempKokkos<LMPDeviceType>);
ComputeStyle(temp/kk/device,ComputeTempKokkos<LMPDeviceType>);
ComputeStyle(temp/kk/host,ComputeTempKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_COMPUTE_TEMP_KOKKOS_H
#define LMP_COMPUTE_TEMP_KOKKOS_H

#include "compute_temp.h"
#include "kokkos_type.h"

namespace LAMMPS_NS {

// OPT == 0: original kernel. OPT != 0: optimized kernel, OPT = 4 | COALESCED | UNROLL<<1
// (env LMP_KK_TEMP_COALESCED / LMP_KK_TEMP_UNROLL; LMP_KK_TEMP_FLOAT is a runtime flag)
template<int RMASS, int OPT = 0>
struct TagComputeTempScalar{};

template<int RMASS>
struct TagComputeTempVector{};

template<class DeviceType>
class ComputeTempKokkos : public ComputeTemp {
 public:

  struct s_CTEMP {
    double t0, t1, t2, t3, t4, t5;
// NOLINTNEXTLINE
    KOKKOS_INLINE_FUNCTION
    s_CTEMP() {
      t0 = t1 = t2 = t3 = t4 = t5 = 0.0;
    }
// NOLINTNEXTLINE
    KOKKOS_INLINE_FUNCTION
    s_CTEMP& operator+=(const s_CTEMP &rhs) {
      t0 += rhs.t0;
      t1 += rhs.t1;
      t2 += rhs.t2;
      t3 += rhs.t3;
      t4 += rhs.t4;
      t5 += rhs.t5;
      return *this;
    }
  };

  typedef s_CTEMP CTEMP;
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;
  typedef CTEMP value_type;

  ComputeTempKokkos(class LAMMPS *, int, char **);
  double compute_scalar() override;
  void compute_vector() override;

  template<int RMASS, int OPT>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagComputeTempScalar<RMASS,OPT>, const int&, CTEMP&) const;

  static constexpr int TEMP_UNROLL = 4;   // atoms per work item when unrolled

  template<int RMASS>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(TagComputeTempVector<RMASS>, const int&, CTEMP&) const;

 protected:
  typename AT::t_kkfloat_1d_3_randomread v;
  typename AT::t_kkfloat_1d_randomread rmass;
  typename AT::t_kkfloat_1d_randomread mass;
  typename AT::t_int_1d_randomread type;
  typename AT::t_int_1d_randomread mask;

  int coalesced_flag;  // env LMP_KK_TEMP_COALESCED (memory coalescing)
  int float_flag;      // env LMP_KK_TEMP_FLOAT     (reduced precision)
  int unroll_flag;     // env LMP_KK_TEMP_UNROLL    (loop unrolling)
  int nlocal_kk;       // atoms to reduce (optimized kernel)
  int nwork_kk;        // work items of the optimized kernel
};

}    // namespace LAMMPS_NS

#endif
#endif
