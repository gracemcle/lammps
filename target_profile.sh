# export OPAL_PREFIX=/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/comm_libs/12.9/hpcx/hpcx-2.22.1/ompi

# Profile the LAMMPS Kokkos kernels with each optimization category turned on.
# The optimizations are runtime switches (environment variables) compiled into
# lmp, so lmp only needs to be rebuilt once with the modified sources.
#
# usage: bash target_profile.sh [baseline|memory|precision|unroll ...]
#        (no arguments = profile all four variants)
#
# outputs per variant:
#   ncu_profiles/lammps_<variant>.ncu-rep
#   instruction_counts/counts_<variant>.csv
#   cache_hits/cache_<variant>.csv          (raw: one row per kernel launch)
#   cache_hits/cache_summary_<variant>.csv  (per kernel, hit rates from summed hit/miss counts)

# export TMPDIR=~/tmp
module load nvhpc llvm kokkos

genaspen_dir="/home/gmcle/genaspen" # BRANDON: CHANGE THIS TO WHEREVER YOU WANT TO STORE THE PROFILES
out_dir="$genaspen_dir/kernels/lammps"

# use the freshly built binary, not the (possibly stale) installed lmp in PATH
lmp_bin="${LMP_BIN:-/home/gmcle/lammps/build/lmp}"

# cache metrics: hit rates (L1/TEX and L2, global loads and stores) plus the raw
# hit/miss sector counts, so rates can be combined correctly across launches
# (averaging per-launch percentages would weight a tiny launch like a big one)
# --metric l1tex__t_sectors_pipe_lsu_mem_global_op_atom_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_red_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_atom_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_red_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_tex_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_atom_dot_alu_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_atom_dot_cas_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_atom_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_membar_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_red_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_atom_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_red_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_atom_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_red_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_tex_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_atom_dot_alu_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_atom_dot_cas_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_atom_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_membar_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_red_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum \

cache_metrics=(
  l1tex__t_sectors_pipe_lsu_mem_global_op_atom_lookup_hit.sum
  l1tex__t_sector_pipe_lsu_mem_global_op_ld_hit_rate.pct
  l1tex__t_sector_pipe_lsu_mem_global_op_st_hit_rate.pct
  l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum
  l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum
  l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum
  l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum
  lts__t_sector_hit_rate.pct
  lts__t_sector_op_read_hit_rate.pct
  lts__t_sector_op_write_hit_rate.pct
  lts__t_sectors_lookup_hit.sum
  lts__t_sectors_lookup_miss.sum
  dram__bytes_read.sum
  dram__bytes_write.sum
)
cache_metrics_csv=$(IFS=,; echo "${cache_metrics[*]}")

mkdir -p "$out_dir/ncu_profiles" "$out_dir/instruction_counts" "$out_dir/cache_hits"

# all optimization switches (FixNVE, ComputeTemp, PairLJCut)
all_vars=(
  LMP_KK_NVE_COALESCED LMP_KK_TEMP_COALESCED LMP_KK_LJ_MEM       # memory
  LMP_KK_NVE_FLOAT     LMP_KK_TEMP_FLOAT     LMP_KK_LJ_FLOAT     # precision
  LMP_KK_NVE_UNROLL    LMP_KK_TEMP_UNROLL    LMP_KK_LJ_UNROLL    # unrolling
  # neighbor / comm / domain kernels (precision applies only where noted)
  LMP_KK_NBUILD_MEM LMP_KK_NBUILD_FLOAT LMP_KK_NBUILD_UNROLL        # NPairKokkosBuildFunctor (the only FP32 switch of this batch)
  LMP_KK_PACKCOMM_MEM LMP_KK_PACKCOMM_UNROLL  # PackCommSelfFused
  LMP_KK_BORDER_MEM LMP_KK_BORDER_UNROLL                            # BuildBorderListFunctor
  LMP_KK_BIN_UNROLL                                  # NPairKokkosBinAtomsFunctor, bin_atoms
  LMP_KK_MAXNEIGH_MEM LMP_KK_MAXNEIGH_UNROLL                        # GetMaxNeighs
  LMP_KK_EXCHANGE_UNROLL                        # BuildExchangeListFunctor
  LMP_KK_PACKBORDER_MEM LMP_KK_PACKBORDER_UNROLL                    # AtomVecKokkos_PackBorder
  LMP_KK_UNPACKBORDER_MEM LMP_KK_UNPACKBORDER_UNROLL  # UnpackBorder
  LMP_KK_PBC_MEM LMP_KK_PBC_UNROLL                                  # DomainPBCFunctor
)

# switches turned on for each variant
variant_vars() {
  case "$1" in
    baseline)  echo "" ;;
    memory)    echo "LMP_KK_NVE_COALESCED LMP_KK_TEMP_COALESCED LMP_KK_LJ_MEM LMP_KK_NBUILD_MEM LMP_KK_PACKCOMM_MEM LMP_KK_BORDER_MEM LMP_KK_MAXNEIGH_MEM LMP_KK_PACKBORDER_MEM LMP_KK_UNPACKBORDER_MEM LMP_KK_PBC_MEM" ;;
    precision) echo "LMP_KK_NVE_FLOAT LMP_KK_TEMP_FLOAT LMP_KK_LJ_FLOAT LMP_KK_NBUILD_FLOAT" ;;
    unroll)    echo "LMP_KK_NVE_UNROLL LMP_KK_TEMP_UNROLL LMP_KK_LJ_UNROLL LMP_KK_NBUILD_UNROLL LMP_KK_PACKCOMM_UNROLL LMP_KK_BORDER_UNROLL LMP_KK_BIN_UNROLL LMP_KK_MAXNEIGH_UNROLL LMP_KK_EXCHANGE_UNROLL LMP_KK_PACKBORDER_UNROLL LMP_KK_UNPACKBORDER_UNROLL LMP_KK_PBC_UNROLL" ;;
    *) echo "unknown variant: $1 (use baseline|memory|precision|unroll)" >&2; return 1 ;;
  esac
}

variants=("$@")
[ ${#variants[@]} -eq 0 ] && variants=(baseline memory precision unroll)

for variant in "${variants[@]}"; do
  on_vars=$(variant_vars "$variant") || exit 1

  # start from a clean state so only this variant's switches are on
  for v in "${all_vars[@]}"; do unset "$v"; done
  mpi_env=()
  for v in $on_vars; do
    export "$v=1"
    mpi_env+=(-x "$v")      # forward to the MPI rank explicitly
  done

  # echo "=== testing variant: $variant (${on_vars:-no optimizations}) ==="

  # mpirun -np 1 "${mpi_env[@]}" "$lmp_bin" -k on g 1 -sf kk -in ~/lammps/examples/melt/in.melt

  echo "=== profiling variant: $variant (${on_vars:-no optimizations}) ==="

  ncu --section SourceCounters --section InstructionStats \
      --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
      --metrics "$cache_metrics_csv" \
      --replay-mode kernel \
      -o "$out_dir/ncu_profiles/lammps_$variant" \
      -f \
      mpirun -np 1 "${mpi_env[@]}" "$lmp_bin" -k on g 1 -sf kk -in ~/lammps/examples/melt/in.melt

  ncu -i "$out_dir/ncu_profiles/lammps_$variant.ncu-rep" --page source --csv --print-source sass \
      > "$out_dir/instruction_counts/counts_$variant.csv"

  # cache hit information, one row per kernel launch, then a per-kernel summary
  ncu -i "$out_dir/ncu_profiles/lammps_$variant.ncu-rep" --page raw --csv \
      --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_atom_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_red_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_atom_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_red_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_st_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_ld_lookup_hit.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_tex_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_atom_dot_alu_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_atom_dot_cas_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_atom_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_membar_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_red_lookup_hit.sum,lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_atom_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_red_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_atom_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_red_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_surface_op_st_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_ld_lookup_miss.sum,l1tex__t_sectors_pipe_tex_mem_texture_op_tex_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_atom_dot_alu_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_atom_dot_cas_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_atom_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_membar_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_red_lookup_miss.sum,lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum \
      > "$out_dir/cache_hits/cache_$variant.csv"
  uv run "$out_dir/cache_summary.py" "$out_dir/cache_hits/cache_$variant.csv" \
      > "$out_dir/cache_hits/cache_summary_$variant.csv"
done

for v in "${all_vars[@]}"; do unset "$v"; done
