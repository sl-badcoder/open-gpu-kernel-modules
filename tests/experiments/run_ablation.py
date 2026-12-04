#!/usr/bin/env python3
"""Reload one UVM ablation configuration, then run vLLM separately."""
import argparse
from pathlib import Path
import shlex
import subprocess


def profiles(threshold, base):
    common = dict(
        uvm_cpu_preferred_blocks_enable=1,
        uvm_cpu_preferred_block_promotion_enable=0,
        uvm_perf_access_counter_migration_enable=1,
        uvm_perf_access_counter_threshold=threshold,
        uvm_perf_prefetch_enable=0,
        uvm_perf_access_counter_admission_enable=0,
        uvm_perf_access_counter_admission_coverage_enable=0,
        uvm_perf_access_counter_admission_eviction_enable=0,
        uvm_perf_access_counter_admission_distance_stats_enable=0,
        uvm_perf_access_counter_indicated_pages_enable=0,
        uvm_perf_prefetch_refault_enable=0,
        uvm_perf_adaptive_replacement_admission_enable=0,
        uvm_perf_prefetch_replacement_enable=0,
        uvm_perf_speculative_prefetch_backoff_enable=0,
        uvm_perf_speculative_prefetch_recovery_enable=0,
        uvm_perf_speculative_prefetch_sparse_enable=0,
        uvm_perf_speculative_prefetch_limit_mb=32,
        uvm_perf_speculative_prefetch_reserve_mb=64,
        uvm_perf_eager_eviction_high_watermark=99,
        uvm_perf_eager_eviction_low_watermark=90,
        uvm_perf_eager_eviction_interval_ms=25,
        uvm_perf_eager_eviction_batch_count=16,
        uvm_perf_vab_interval_ms=100,
        uvm_perf_vab_min_residency_ms=100,
        uvm_perf_placement_diagnostics_enable=0,
    )
    if base is not None:
        common['uvm_perf_vab_eviction_linear_base'] = base
    result = {}
    for name, chunk, eager, vab in (
        ('zero', 0, 0, 0),
        ('prefetch', 64, 0, 0),
        ('eager_only', 0, 1, 0),
        ('prefetch_eager_no_vab', 64, 1, 0),
        ('prefetch_vab', 64, 0, 3),
        ('full', 64, 1, 3),
    ):
        result[name] = dict(common, uvm_cpu_preferred_prefetch_chunk_mb=chunk,
                            uvm_perf_eager_eviction_enable=eager, uvm_perf_vab_mode=vab)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('profile', choices=profiles(256, None))
    p.add_argument('--threshold', type=int, default=256)
    p.add_argument('--vab-linear-base', type=lambda s: int(s, 0))
    p.add_argument('--apply', action='store_true', help='Actually unload/reload; otherwise print commands')
    source_root = Path(__file__).resolve().parents[2]
    p.add_argument('--module', type=Path, default=source_root / 'kernel-open/nvidia-uvm.ko',
                   help='Built module to insmod')
    p.add_argument('--reload-script', type=Path,
                   help='Optional existing bash reload script accepting name=value arguments')
    args = p.parse_args()
    if not 1 <= args.threshold <= 65535: p.error('Threshold must be 1..65535')
    if args.vab_linear_base is not None and not 0 <= args.vab_linear_base < 2**64 - 1:
        p.error('Invalid VAB linear base')
    config = profiles(args.threshold, args.vab_linear_base)[args.profile]
    if config['uvm_perf_vab_mode'] and args.vab_linear_base is None:
        p.error('VAB profiles require --vab-linear-base with a verified hardware mapping')
    if args.profile in ('eager_only', 'prefetch_eager_no_vab'):
        print('NOTE: VAB is off; this profile cannot perform background victim reclaim.', flush=True)
    options = [f'{key}={value}' for key, value in config.items()]
    if args.reload_script:
        commands = [['bash', str(args.reload_script.resolve()), *options]]
    else:
        commands = [['sudo', 'modprobe', '-r', 'nvidia_uvm'],
                    ['sudo', 'insmod', str(args.module.resolve()), *options]]
    for command in commands:
        print(shlex.join(command), flush=True)
    if not args.apply:
        print('Preview only. Add --apply to reload this profile.')
        return
    if args.reload_script:
        if not args.reload_script.is_file(): p.error('Reload script does not exist')
    elif not args.module.is_file():
        p.error('Built module does not exist; set --module to its path')
    for command in commands:
        subprocess.run(command, check=True)
    params = Path('/sys/module/nvidia_uvm/parameters')
    for key, value in config.items():
        observed = (params / key).read_text().strip()
        observed = {'Y': '1', 'N': '0'}.get(observed, observed)
        if observed != str(value):
            raise RuntimeError(f'{key}: wanted {value}, loaded {observed!r}')
    print(f'Loaded and verified {args.profile}. You can now start vLLM.')


if __name__ == '__main__':
    main()
