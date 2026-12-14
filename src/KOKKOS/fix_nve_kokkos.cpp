// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_nve_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"

#include <cstdlib>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
FixNVEKokkos<DeviceType>::FixNVEKokkos(LAMMPS *lmp, int narg, char **arg) :
  FixNVE(lmp, narg, arg)
{
  kokkosable = 1;
  fuse_integrate_flag = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;

  datamask_read = X_MASK | V_MASK | F_MASK | MASK_MASK | RMASS_MASK | TYPE_MASK;
  datamask_modify = X_MASK | V_MASK;

  // OPTIMIZATION toggles (see fix_nve_kokkos.h)
  auto envflag = [](const char *name) {
    const char *env = std::getenv(name);
    return (env && std::atoi(env) != 0) ? 1 : 0;
  };
  coalesced_flag = envflag("LMP_KK_NVE_COALESCED");
  float_flag = envflag("LMP_KK_NVE_FLOAT");
  unroll_flag = envflag("LMP_KK_NVE_UNROLL");
  nlocal_kk = nwork_kk = 0;

  // sanity check: report which optimizations are active
  if ((coalesced_flag || float_flag || unroll_flag) && comm->me == 0)
    utils::logmesg(lmp, "KOKKOS OPT fix {} ({}): memory(coalesced)={} precision(float)={} unroll={}\n",
                   style, (execution_space == Device) ? "device" : "host",
                   coalesced_flag, float_flag, unroll_flag);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void FixNVEKokkos<DeviceType>::init()
{
  FixNVE::init();

  atomKK->k_mass.modify_host();
  atomKK->k_mass.sync<DeviceType>();
}

/* ----------------------------------------------------------------------
   allow for both per-type and per-atom mass
------------------------------------------------------------------------- */

template<class DeviceType>
void FixNVEKokkos<DeviceType>::initial_integrate(int /*vflag*/)
{
  atomKK->sync(execution_space,datamask_read);
  atomKK->modified(execution_space,datamask_modify);

  x = atomKK->k_x.view<DeviceType>();
  v = atomKK->k_v.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  rmass = atomKK->k_rmass.view<DeviceType>();
  mass = atomKK->k_mass.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  mask = atomKK->k_mask.view<DeviceType>();
  int nlocal = atomKK->nlocal;
  if (igroup == atomKK->firstgroup) nlocal = atomKK->nfirst;

  if (coalesced_flag || float_flag || unroll_flag) {
    launch_opt<FixNVEKokkosInitialIntegrateFunctor>(nlocal);
  } else if (rmass.data()) {
    FixNVEKokkosInitialIntegrateFunctor<DeviceType,1> functor(this);
    Kokkos::parallel_for(nlocal,functor);
  } else {
    FixNVEKokkosInitialIntegrateFunctor<DeviceType,0> functor(this);
    Kokkos::parallel_for(nlocal,functor);
  }
}

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::initial_integrate_item(int i) const
{
  const KK_FLOAT dtf_kk = static_cast<KK_FLOAT>(dtf);
  const KK_FLOAT dtv_kk = static_cast<KK_FLOAT>(dtv);
  if (mask[i] & groupbit) {
    const KK_FLOAT dtfm = dtf_kk / mass[type[i]];
    v(i,0) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,0)), v(i,0));
    v(i,1) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,1)), v(i,1));
    v(i,2) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,2)), v(i,2));
    x(i,0) = Kokkos::fma(dtv_kk, v(i,0), x(i,0));
    x(i,1) = Kokkos::fma(dtv_kk, v(i,1), x(i,1));
    x(i,2) = Kokkos::fma(dtv_kk, v(i,2), x(i,2));
  }
}

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::initial_integrate_rmass_item(int i) const
{
  const KK_FLOAT dtf_kk = static_cast<KK_FLOAT>(dtf);
  const KK_FLOAT dtv_kk = static_cast<KK_FLOAT>(dtv);
  if (mask[i] & groupbit) {
    const KK_FLOAT dtfm = dtf_kk / rmass[i];
    v(i,0) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,0)), v(i,0));
    v(i,1) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,1)), v(i,1));
    v(i,2) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,2)), v(i,2));
    x(i,0) = Kokkos::fma(dtv_kk, v(i,0), x(i,0));
    x(i,1) = Kokkos::fma(dtv_kk, v(i,1), x(i,1));
    x(i,2) = Kokkos::fma(dtv_kk, v(i,2), x(i,2));
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void FixNVEKokkos<DeviceType>::final_integrate()
{
  atomKK->sync(execution_space,V_MASK | F_MASK | MASK_MASK | RMASS_MASK | TYPE_MASK);
  atomKK->modified(execution_space,V_MASK);

  v = atomKK->k_v.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  rmass = atomKK->k_rmass.view<DeviceType>();
  mass = atomKK->k_mass.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  mask = atomKK->k_mask.view<DeviceType>();
  int nlocal = atomKK->nlocal;
  if (igroup == atomKK->firstgroup) nlocal = atomKK->nfirst;

  if (coalesced_flag || float_flag || unroll_flag) {
    launch_opt<FixNVEKokkosFinalIntegrateFunctor>(nlocal);
  } else if (rmass.data()) {
    FixNVEKokkosFinalIntegrateFunctor<DeviceType,1> functor(this);
    Kokkos::parallel_for(nlocal,functor);
  } else {
    FixNVEKokkosFinalIntegrateFunctor<DeviceType,0> functor(this);
    Kokkos::parallel_for(nlocal,functor);
  }

  // debug
  //atomKK->sync(Host,datamask_read);
}

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::final_integrate_item(int i) const
{
  const KK_FLOAT dtf_kk = static_cast<KK_FLOAT>(dtf);
  if (mask[i] & groupbit) {
    const KK_FLOAT dtfm = dtf_kk / mass[type[i]];
    v(i,0) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,0)), v(i,0));
    v(i,1) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,1)), v(i,1));
    v(i,2) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,2)), v(i,2));
  }
}

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::final_integrate_rmass_item(int i) const
{
  const KK_FLOAT dtf_kk = static_cast<KK_FLOAT>(dtf);
  if (mask[i] & groupbit) {
    const KK_FLOAT dtfm = dtf_kk / rmass[i];
    v(i,0) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,0)), v(i,0));
    v(i,1) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,1)), v(i,1));
    v(i,2) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,2)), v(i,2));
  }
}

/* ----------------------------------------------------------------------
   allow for both per-type and per-atom mass
------------------------------------------------------------------------- */

template<class DeviceType>
void FixNVEKokkos<DeviceType>::fused_integrate(int /*vflag*/)
{
  atomKK->sync(execution_space,datamask_read);

  x = atomKK->k_x.view<DeviceType>();
  v = atomKK->k_v.view<DeviceType>();
  f = atomKK->k_f.view<DeviceType>();
  rmass = atomKK->k_rmass.view<DeviceType>();
  mass = atomKK->k_mass.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  mask = atomKK->k_mask.view<DeviceType>();
  int nlocal = atomKK->nlocal;
  if (igroup == atomKK->firstgroup) nlocal = atomKK->nfirst;

  if (coalesced_flag || float_flag || unroll_flag) {
    launch_opt<FixNVEKokkosFusedIntegrateFunctor>(nlocal);
  } else if (rmass.data()) {
    FixNVEKokkosFusedIntegrateFunctor<DeviceType,1> functor(this);
    Kokkos::parallel_for(nlocal,functor);
  } else {
    FixNVEKokkosFusedIntegrateFunctor<DeviceType,0> functor(this);
    Kokkos::parallel_for(nlocal,functor);
  }

  atomKK->modified(execution_space,datamask_modify);
}

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::fused_integrate_item(int i) const
{
  const KK_FLOAT dtf_kk = static_cast<KK_FLOAT>(dtf);
  const KK_FLOAT dtv_kk = static_cast<KK_FLOAT>(dtv);
  if (mask[i] & groupbit) {
    const KK_FLOAT dtfm = static_cast<KK_FLOAT>(2.0) * dtf_kk / mass[type[i]];
    v(i,0) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,0)), v(i,0));
    v(i,1) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,1)), v(i,1));
    v(i,2) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,2)), v(i,2));
    x(i,0) = Kokkos::fma(dtv_kk, v(i,0), x(i,0));
    x(i,1) = Kokkos::fma(dtv_kk, v(i,1), x(i,1));
    x(i,2) = Kokkos::fma(dtv_kk, v(i,2), x(i,2));
  }
}

template<class DeviceType>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::fused_integrate_rmass_item(int i) const
{
  const KK_FLOAT dtf_kk = static_cast<KK_FLOAT>(dtf);
  const KK_FLOAT dtv_kk = static_cast<KK_FLOAT>(dtv);
  if (mask[i] & groupbit) {
    const KK_FLOAT dtfm = static_cast<KK_FLOAT>(2.0) * dtf_kk / rmass[i];
    v(i,0) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,0)), v(i,0));
    v(i,1) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,1)), v(i,1));
    v(i,2) = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,2)), v(i,2));
    x(i,0) = Kokkos::fma(dtv_kk, v(i,0), x(i,0));
    x(i,1) = Kokkos::fma(dtv_kk, v(i,1), x(i,1));
    x(i,2) = Kokkos::fma(dtv_kk, v(i,2), x(i,2));
  }
}

/* ----------------------------------------------------------------------
   OPTIMIZED KERNELS (env LMP_KK_NVE_COALESCED / _FLOAT / _UNROLL)
   launch_opt: sets the work decomposition and picks the instantiation
------------------------------------------------------------------------- */

template<class DeviceType>
template<template<class,int,int> class Functor>
void FixNVEKokkos<DeviceType>::launch_opt(int nlocal)
{
  const int nelem = coalesced_flag ? 3*nlocal : nlocal;
  const int nunroll = unroll_flag ? NVE_UNROLL : 1;
  nlocal_kk = nlocal;
  nwork_kk = (nelem + nunroll - 1) / nunroll;
  const int opt = 4 | coalesced_flag | (unroll_flag << 1);

  if (rmass.data()) {
    switch (opt) {
    case 4: { Functor<DeviceType,1,4> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    case 5: { Functor<DeviceType,1,5> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    case 6: { Functor<DeviceType,1,6> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    default: { Functor<DeviceType,1,7> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    }
  } else {
    switch (opt) {
    case 4: { Functor<DeviceType,0,4> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    case 5: { Functor<DeviceType,0,5> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    case 6: { Functor<DeviceType,0,6> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    default: { Functor<DeviceType,0,7> functor(this); Kokkos::parallel_for(nwork_kk,functor); break; }
    }
  }
}

/* ----------------------------------------------------------------------
   work item w handles elements w, w+nwork, ... (UNROLL of them);
   an element is a whole atom, or with COALESCED one (atom,dim) component
   e -> atom e/3, dim e%3, so x/v/f(i,d) is element e of a contiguous array
------------------------------------------------------------------------- */

#if defined(__CUDA_ARCH__) || defined(__NVCOMPILER) || defined(__HIP_DEVICE_COMPILE__)
#define LMP_KK_NVE_PRAGMA_UNROLL _Pragma("unroll")
#else
#define LMP_KK_NVE_PRAGMA_UNROLL
#endif

template<class DeviceType>
template<int RMASS, int MODE, int OPT>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::opt_item(int w) const
{
  constexpr int COALESCED = OPT & 1;
  constexpr int UNROLL = (OPT & 2) ? NVE_UNROLL : 1;
  const int nelem = COALESCED ? 3*nlocal_kk : nlocal_kk;

  LMP_KK_NVE_PRAGMA_UNROLL
  for (int u = 0; u < UNROLL; ++u) {
    const int e = w + u*nwork_kk;
    if (e < nelem) {
      if (COALESCED) {
        const int i = e / 3;
        const int d = e - 3*i;
        opt_update<RMASS,MODE>(i, d, d+1);
      } else {
        opt_update<RMASS,MODE>(e, 0, 3);
      }
    }
  }
}

/* ----------------------------------------------------------------------
   update components [dlo,dhi) of atom i; same math as the original
   kernels, or with float_flag the increments in FP32
------------------------------------------------------------------------- */

template<class DeviceType>
template<int RMASS, int MODE>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void FixNVEKokkos<DeviceType>::opt_update(int i, int dlo, int dhi) const
{
  if (!(mask[i] & groupbit)) return;

  KK_FLOAT dtf_kk = static_cast<KK_FLOAT>(dtf);
  if (MODE == NVE_KK_FUSED) dtf_kk = static_cast<KK_FLOAT>(2.0) * dtf_kk;
  const KK_FLOAT m = RMASS ? rmass[i] : mass[type[i]];

  if (float_flag) {
    const float dtfmf = static_cast<float>(dtf_kk) / static_cast<float>(m);
    const float dtvf = static_cast<float>(dtv);
    for (int d = dlo; d < dhi; ++d) {
      const KK_FLOAT vnew = v(i,d) + static_cast<KK_FLOAT>(dtfmf * static_cast<float>(f(i,d)));
      v(i,d) = vnew;
      if (MODE != NVE_KK_FINAL)
        x(i,d) += static_cast<KK_FLOAT>(dtvf * static_cast<float>(vnew));
    }
  } else {
    const KK_FLOAT dtfm = dtf_kk / m;
    const KK_FLOAT dtv_kk = static_cast<KK_FLOAT>(dtv);
    for (int d = dlo; d < dhi; ++d) {
      const KK_FLOAT vnew = Kokkos::fma(dtfm, static_cast<KK_FLOAT>(f(i,d)), v(i,d));
      v(i,d) = vnew;
      if (MODE != NVE_KK_FINAL)
        x(i,d) = Kokkos::fma(dtv_kk, vnew, x(i,d));
    }
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void FixNVEKokkos<DeviceType>::cleanup_copy()
{
  id = style = nullptr;
  vatom = nullptr;
}

/* ---------------------------------------------------------------------- */

namespace LAMMPS_NS {
template class FixNVEKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class FixNVEKokkos<LMPHostType>;
#endif
}

