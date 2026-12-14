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

#ifdef FIX_CLASS
// clang-format off
FixStyle(nve/kk,FixNVEKokkos<LMPDeviceType>);
FixStyle(nve/kk/device,FixNVEKokkos<LMPDeviceType>);
FixStyle(nve/kk/host,FixNVEKokkos<LMPHostType>);
// clang-format on
#else

// clang-format off
#ifndef LMP_FIX_NVE_KOKKOS_H
#define LMP_FIX_NVE_KOKKOS_H

#include "fix_nve.h"
#include "kokkos_type.h"

namespace LAMMPS_NS {

template<class DeviceType>
class FixNVEKokkos;

template <class DeviceType, int RMass, int Opt = 0>
struct FixNVEKokkosInitialIntegrateFunctor;

template <class DeviceType, int RMass, int Opt = 0>
struct FixNVEKokkosFinalIntegrateFunctor;

template <class DeviceType, int RMass, int Opt = 0>
struct FixNVEKokkosFusedIntegrateFunctor;

template<class DeviceType>
class FixNVEKokkos : public FixNVE {
 public:
  typedef ArrayTypes<DeviceType> AT;

  FixNVEKokkos(class LAMMPS *, int, char **);

  void cleanup_copy();
  void init() override;
  void initial_integrate(int) override;
  void final_integrate() override;
  void fused_integrate(int) override;

// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void initial_integrate_item(int) const;
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void initial_integrate_rmass_item(int) const;
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void final_integrate_item(int) const;
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void final_integrate_rmass_item(int) const;
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void fused_integrate_item(int) const;
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void fused_integrate_rmass_item(int) const;

  // OPTIMIZATIONS (any combination, all default off):
  //  LMP_KK_NVE_COALESCED=1 memory: one work element per (atom,dim) component
  //    k in [0,3*nlocal), so a warp touches 32 consecutive doubles of the AoS
  //    (LayoutRight) x/v/f arrays -> fully coalesced transactions instead of
  //    3 loads per array with a 24B stride.
  //  LMP_KK_NVE_FLOAT=1 precision: dt*f/m and dt*v increments (including the
  //    division) evaluated in FP32; x and v state stays in KK_FLOAT.
  //  LMP_KK_NVE_UNROLL=1 unrolling: each work item handles NVE_UNROLL
  //    elements (strided by the number of work items, so still coalesced)
  //    in a fully unrolled loop -> more independent loads in flight (ILP).
  // Functor template parameter Opt: 0 = original kernel, otherwise
  // Opt = 4 | COALESCED | UNROLL<<1 (precision is a uniform runtime branch).
  static constexpr int NVE_UNROLL = 4;

  template<int RMASS, int MODE, int OPT>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void opt_item(int) const;

  template<int RMASS, int MODE>
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void opt_update(int i, int dlo, int dhi) const;

  int coalesced_flag;   // env LMP_KK_NVE_COALESCED
  int float_flag;       // env LMP_KK_NVE_FLOAT
  int unroll_flag;      // env LMP_KK_NVE_UNROLL
  int nlocal_kk;        // atoms handled by the optimized kernel
  int nwork_kk;         // work items of the optimized kernel

  template<template<class,int,int> class Functor>
  void launch_opt(int nlocal);

 private:

  typename AT::t_kkfloat_1d_3_lr x;
  typename AT::t_kkfloat_1d_3 v;
  typename AT::t_kkacc_1d_3_const f;
  typename AT::t_kkfloat_1d rmass;
  typename AT::t_kkfloat_1d mass;
  typename AT::t_int_1d type;
  typename AT::t_int_1d mask;
};

// integrate modes for opt_item()
enum { NVE_KK_INITIAL = 0, NVE_KK_FINAL = 1, NVE_KK_FUSED = 2 };

template <class DeviceType, int RMass, int Opt>
struct FixNVEKokkosInitialIntegrateFunctor  {
  typedef DeviceType  device_type ;
  FixNVEKokkos<DeviceType> c;

  FixNVEKokkosInitialIntegrateFunctor(FixNVEKokkos<DeviceType>* c_ptr):
  c(*c_ptr) {c.cleanup_copy();};
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(const int i) const {
    if constexpr (Opt != 0) c.template opt_item<RMass,NVE_KK_INITIAL,Opt>(i);
    else if (RMass) c.initial_integrate_rmass_item(i);
    else c.initial_integrate_item(i);
  }
};

template <class DeviceType, int RMass, int Opt>
struct FixNVEKokkosFinalIntegrateFunctor  {
  typedef DeviceType  device_type ;
  FixNVEKokkos<DeviceType> c;

  FixNVEKokkosFinalIntegrateFunctor(FixNVEKokkos<DeviceType>* c_ptr):
  c(*c_ptr) {c.cleanup_copy();};
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(const int i) const {
    if constexpr (Opt != 0) c.template opt_item<RMass,NVE_KK_FINAL,Opt>(i);
    else if (RMass) c.final_integrate_rmass_item(i);
    else c.final_integrate_item(i);
  }
};

template <class DeviceType, int RMass, int Opt>
struct FixNVEKokkosFusedIntegrateFunctor  {
  typedef DeviceType  device_type ;
  FixNVEKokkos<DeviceType> c;

  FixNVEKokkosFusedIntegrateFunctor(FixNVEKokkos<DeviceType>* c_ptr):
  c(*c_ptr) {c.cleanup_copy();};
// NOLINTNEXTLINE
  KOKKOS_INLINE_FUNCTION
  void operator()(const int i) const {
    if constexpr (Opt != 0)
      c.template opt_item<RMass,NVE_KK_FUSED,Opt>(i);
    else if (RMass)
      c.fused_integrate_rmass_item(i);
    else
      c.fused_integrate_item(i);
  }
};

}

#endif
#endif

