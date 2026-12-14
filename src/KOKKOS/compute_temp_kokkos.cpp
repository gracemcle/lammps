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

#include "compute_temp_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "update.h"

#include <cstdlib>

#if defined(__CUDA_ARCH__) || defined(__NVCOMPILER) || defined(__HIP_DEVICE_COMPILE__)
#define LMP_KK_TEMP_PRAGMA_UNROLL _Pragma("unroll")
#else
#define LMP_KK_TEMP_PRAGMA_UNROLL
#endif

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

template<class DeviceType>
ComputeTempKokkos<DeviceType>::ComputeTempKokkos(LAMMPS *lmp, int narg, char **arg) :
  ComputeTemp(lmp, narg, arg)
{
  kokkosable = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;

  datamask_read = V_MASK | MASK_MASK | RMASS_MASK | TYPE_MASK;
  datamask_modify = EMPTY_MASK;

  // OPTIMIZATION toggles (any combination, all default off):
  //   LMP_KK_TEMP_COALESCED=1  memory:    one work element per (atom,dim) component
  //   LMP_KK_TEMP_FLOAT=1      precision: per-element KE term in FP32 (sum stays FP64)
  //   LMP_KK_TEMP_UNROLL=1     unrolling: TEMP_UNROLL elements per work item
  auto envflag = [](const char *name) {
    const char *env = std::getenv(name);
    return (env && std::atoi(env) != 0) ? 1 : 0;
  };
  coalesced_flag = envflag("LMP_KK_TEMP_COALESCED");
  float_flag = envflag("LMP_KK_TEMP_FLOAT");
  unroll_flag = envflag("LMP_KK_TEMP_UNROLL");
  nlocal_kk = nwork_kk = 0;

  // sanity check: report which optimizations are active
  if ((coalesced_flag || float_flag || unroll_flag) && comm->me == 0)
    utils::logmesg(lmp, "KOKKOS OPT compute {} ({}): memory(coalesced)={} precision(float)={} unroll={}\n",
                   style, (execution_space == Device) ? "device" : "host",
                   coalesced_flag, float_flag, unroll_flag);
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
double ComputeTempKokkos<DeviceType>::compute_scalar()
{
  atomKK->sync(execution_space,datamask_read);
  atomKK->k_mass.sync<DeviceType>();

  invoked_scalar = update->ntimestep;

  v = atomKK->k_v.view<DeviceType>();
  if (atomKK->rmass)
    rmass = atomKK->k_rmass.view<DeviceType>();
  else
    mass = atomKK->k_mass.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  mask = atomKK->k_mask.view<DeviceType>();
  int nlocal = atom->nlocal;

  double t = 0.0;
  CTEMP t_kk;

  copymode = 1;
  if (coalesced_flag || float_flag || unroll_flag) {
    // optimized path: OPT = 4 | coalesced | unroll<<1 (precision is a uniform runtime branch)
    const int nelem = coalesced_flag ? 3*nlocal : nlocal;
    const int nunroll = unroll_flag ? TEMP_UNROLL : 1;
    nlocal_kk = nlocal;
    nwork_kk = (nelem + nunroll - 1) / nunroll;
    const int opt = 4 | coalesced_flag | (unroll_flag << 1);
    if (atomKK->rmass) {
      switch (opt) {
      case 4: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<1,4> >(0,nwork_kk),*this,t_kk); break;
      case 5: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<1,5> >(0,nwork_kk),*this,t_kk); break;
      case 6: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<1,6> >(0,nwork_kk),*this,t_kk); break;
      default: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<1,7> >(0,nwork_kk),*this,t_kk); break;
      }
    } else {
      switch (opt) {
      case 4: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<0,4> >(0,nwork_kk),*this,t_kk); break;
      case 5: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<0,5> >(0,nwork_kk),*this,t_kk); break;
      case 6: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<0,6> >(0,nwork_kk),*this,t_kk); break;
      default: Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<0,7> >(0,nwork_kk),*this,t_kk); break;
      }
    }
  } else if (atomKK->rmass)
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<1> >(0,nlocal),*this,t_kk);
  else
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempScalar<0> >(0,nlocal),*this,t_kk);
  copymode = 0;

  t = t_kk.t0; // could make this more efficient

  MPI_Allreduce(&t,&scalar,1,MPI_DOUBLE,MPI_SUM,world);
  if (dynamic) dof_compute();
  if (dof < 0.0 && natoms_temp > 0.0)
    error->all(FLERR,"Temperature compute degrees of freedom < 0");
  scalar *= tfactor;

  return scalar;
}

template<class DeviceType>
template<int RMASS, int OPT>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void ComputeTempKokkos<DeviceType>::operator()(TagComputeTempScalar<RMASS,OPT>, const int &ii, CTEMP& t_kk) const {
  if constexpr (OPT == 0) {
    // original kernel
    const int i = ii;
    if (RMASS) {
      if (mask[i] & groupbit)
        t_kk.t0 += static_cast<double>((v(i,0)*v(i,0) + v(i,1)*v(i,1) + v(i,2)*v(i,2)) * rmass[i]);
    } else {
      if (mask[i] & groupbit)
        t_kk.t0 += static_cast<double>((v(i,0)*v(i,0) + v(i,1)*v(i,1) + v(i,2)*v(i,2)) *
          mass[type[i]]);
    }
  } else {
    // optimized kernel
    //  COALESCED: element e is component e%3 of atom e/3 -> a warp reads 32
    //             consecutive doubles of the AoS v array (fully coalesced)
    //  UNROLL:    elements ii, ii+nwork, ... (still coalesced across the warp)
    //             with independent register accumulators (ILP)
    //  float_flag: per-element term evaluated in FP32, accumulated in FP64
    constexpr int COALESCED = OPT & 1;
    constexpr int UNROLL = (OPT & 2) ? TEMP_UNROLL : 1;
    const int nelem = COALESCED ? 3*nlocal_kk : nlocal_kk;
    double acc[UNROLL];
    LMP_KK_TEMP_PRAGMA_UNROLL
    for (int u = 0; u < UNROLL; ++u) {
      const int e = ii + u*nwork_kk;
      acc[u] = 0.0;
      if (e < nelem) {
        const int i = COALESCED ? e / 3 : e;
        if (mask[i] & groupbit) {
          const KK_FLOAT m = RMASS ? rmass[i] : mass[type[i]];
          if (COALESCED) {
            const KK_FLOAT vc = v(i, e - 3*i);
            if (float_flag) {
              const float vf = static_cast<float>(vc);
              acc[u] = static_cast<double>(vf*vf*static_cast<float>(m));
            } else {
              acc[u] = static_cast<double>(vc*vc*m);
            }
          } else {
            if (float_flag) {
              const float vx = static_cast<float>(v(i,0));
              const float vy = static_cast<float>(v(i,1));
              const float vz = static_cast<float>(v(i,2));
              acc[u] = static_cast<double>((vx*vx + vy*vy + vz*vz) * static_cast<float>(m));
            } else {
              acc[u] = static_cast<double>((v(i,0)*v(i,0) + v(i,1)*v(i,1) + v(i,2)*v(i,2)) * m);
            }
          }
        }
      }
    }
    double sum = 0.0;
    LMP_KK_TEMP_PRAGMA_UNROLL
    for (int u = 0; u < UNROLL; ++u) sum += acc[u];
    t_kk.t0 += sum;
  }
}

/* ---------------------------------------------------------------------- */

template<class DeviceType>
void ComputeTempKokkos<DeviceType>::compute_vector()
{
  atomKK->sync(execution_space,datamask_read);
  atomKK->k_mass.sync<DeviceType>();

  int i;

  invoked_vector = update->ntimestep;

  v = atomKK->k_v.view<DeviceType>();
  if (atomKK->rmass)
    rmass = atomKK->k_rmass.view<DeviceType>();
  else
    mass = atomKK->k_mass.view<DeviceType>();
  type = atomKK->k_type.view<DeviceType>();
  mask = atomKK->k_mask.view<DeviceType>();
  int nlocal = atom->nlocal;

  double t[6];
  for (i = 0; i < 6; i++) t[i] = 0.0;
  CTEMP t_kk;

  copymode = 1;
  if (atomKK->rmass)
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempVector<1> >(0,nlocal),*this,t_kk);
  else
    Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagComputeTempVector<0> >(0,nlocal),*this,t_kk);
  copymode = 0;

  t[0] = t_kk.t0;
  t[1] = t_kk.t1;
  t[2] = t_kk.t2;
  t[3] = t_kk.t3;
  t[4] = t_kk.t4;
  t[5] = t_kk.t5;

  MPI_Allreduce(t,vector,6,MPI_DOUBLE,MPI_SUM,world);
  for (i = 0; i < 6; i++) vector[i] *= force->mvv2e;
}

template<class DeviceType>
template<int RMASS>
// NOLINTNEXTLINE
KOKKOS_INLINE_FUNCTION
void ComputeTempKokkos<DeviceType>::operator()(TagComputeTempVector<RMASS>, const int &i, CTEMP& t_kk) const {
  if (mask[i] & groupbit) {
    KK_FLOAT massone = 0.0;
    if (RMASS) massone = rmass[i];
    else massone = mass[type[i]];
    t_kk.t0 += static_cast<double>(massone * v(i,0)*v(i,0));
    t_kk.t1 += static_cast<double>(massone * v(i,1)*v(i,1));
    t_kk.t2 += static_cast<double>(massone * v(i,2)*v(i,2));
    t_kk.t3 += static_cast<double>(massone * v(i,0)*v(i,1));
    t_kk.t4 += static_cast<double>(massone * v(i,0)*v(i,2));
    t_kk.t5 += static_cast<double>(massone * v(i,1)*v(i,2));
  }
}

namespace LAMMPS_NS {
template class ComputeTempKokkos<LMPDeviceType>;
#ifdef LMP_KOKKOS_GPU
template class ComputeTempKokkos<LMPHostType>;
#endif
}
