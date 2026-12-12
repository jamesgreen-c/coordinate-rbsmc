"""Run independent Particle Gibbs chains in spawned CPU processes.

Requires the accompanying training.py, which adds pbar_position/pbar_desc
keyword arguments to ParticleGibbs.run(). All JAX/project imports stay inside
functions so workers can set CPU affinity before JAX initialises its pools.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import multiprocessing as mp
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--M", type=int, default=1, help="Number of chains.")
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Maximum simultaneous chains (default: min(M, available CPUs)).",
    )
    parser.add_argument("--N", type=int, default=31)
    parser.add_argument("--kernel", type=int, default=1)
    parser.add_argument("--backward-mode", choices=("ancestral", "ffbsi", "reduced"), default=None)
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--no-backward", dest="backward", action="store_false")
    parser.set_defaults(backward=True)
    parser.add_argument("--burnin", type=int, default=500)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--saved-paths", type=int, default=None)
    parser.add_argument("--eta-trace-bonds", type=int, nargs="+",
                        help="One to three zero-based bond indices in plot order (default: first three available).")
    parser.add_argument("--theta-repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-debug", dest="debug", action="store_false")
    parser.set_defaults(debug=False)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--posterior-results", type=Path, default=None,
        help="Results directory containing data.npz from which to load posterior R and alpha.",
    )
    args = parser.parse_args()
    bonds = args.eta_trace_bonds
    if bonds is not None and (len(bonds) > 3 or len(set(bonds)) != len(bonds) or min(bonds) < 0):
        parser.error("--eta-trace-bonds requires one to three distinct non-negative indices.")
    if args.M < 1:
        parser.error("--M must be positive.")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive.")
    return args


def _available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def _init_worker(output_lock, worker_counter, cpu_groups):
    """Initialise each spawned process before it imports NumPy or JAX."""
    with worker_counter.get_lock():
        index = worker_counter.value
        worker_counter.value += 1
    cpus = cpu_groups[index % len(cpu_groups)]
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)

    os.environ["JAX_PLATFORMS"] = "cpu"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(len(cpus))

    from tqdm import tqdm
    tqdm.set_lock(output_lock)


def _setup(args):
    import jax
    jax.config.update("jax_enable_x64", True)

    from rbsmc.utils.common import force_move
    from rbsmc.utils.resamplings import killing
    from rbsmc.smc import SMC
    from rbsmc.bayesian.training import Config
    from experiments.trace.data import get_data
    from experiments.trace.dataset import get_posterior_R_and_alpha
    from experiments.kernels import KernelType

    dataset = get_data("files/cleaned_trace.csv") # , n_bonds=10)
    if args.eta_trace_bonds is not None and max(args.eta_trace_bonds) >= dataset.D:
        raise ValueError(f"--eta-trace-bonds indices must be below {dataset.D}.")
    if args.posterior_results is not None:
        R, alpha = get_posterior_R_and_alpha(args.posterior_results.expanduser().resolve())
        init_params = {"R": R, "alpha": alpha}
    else:
        init_params = {}

    kernel = KernelType(args.kernel).kernel_maker(N=args.N, D=dataset.D, dts=dataset.dts)
    backward_mode = args.backward_mode or ("ffbsi" if args.backward else "ancestral")
    if backward_mode == "reduced" and kernel.name != "RB_CSMC":
        raise ValueError("--backward-mode=reduced is available only for the RB_CSMC kernel.")

    kwargs = dict(resampling_func=killing, ancestor_move_func=force_move)
    if kernel.name == "RB_CSMC":
        kwargs["backward_mode"] = backward_mode
    else:
        kwargs["backward"] = backward_mode == "ffbsi"

    smc = SMC(fk=kernel, conditional=True, kwargs=kwargs)
    config = Config(
        samples=args.samples, burnin=args.burnin, theta_steps=args.theta_repeat,
        seed=args.seed, thin=args.thin, saved_paths=args.saved_paths,
        debug=args.debug,
    )
    return dataset, init_params, kernel.name, backward_mode, smc, config


def _run_chain(m, args):
    """Only small CLI arguments are sent to workers; no JAX objects are pickled."""
    dataset, init_params, _, _, smc, config = _setup(args)

    import numpy as np
    from jax import tree_util
    from rbsmc.bayesian.training import ParticleGibbs
    from rbsmc.bayesian.gibbs import Gibbs
    from experiments.gibbs import make_blocks

    blocks = make_blocks(D=dataset.D, full_inference=True, ralpha=args.posterior_results is None)
    sampler = ParticleGibbs(
        smc=smc, gibbs=Gibbs(blocks=blocks), config=replace(config, seed=config.seed + m),
    )
    references, params, rates, times = sampler.run(
        dataset.data, dataset.dts, init_params,
        eta_trace_bonds=args.eta_trace_bonds or list(range(min(3, dataset.D))),
        pbar_position=m, pbar_desc=f"Chain {m + 1}/{args.M} (seed {config.seed + m})",
    )
    # Transfer host arrays, preserving the concrete reference NamedTuple.
    return (
        tree_util.tree_map(np.asarray, references),
        tree_util.tree_map(np.asarray, params),
        np.asarray(rates),
        float(times[-1]),
        float(times[-1] - times[args.burnin]),
        sampler.eta_trace,
    )


def experiment(args, workers, cpu_groups):
    import numpy as np
    from jax import tree_util
    from tqdm import tqdm

    context = mp.get_context("spawn")
    output_lock = context.RLock()
    worker_counter = context.Value("i", 0)
    tqdm.set_lock(output_lock)
    results = [None] * args.M

    # Reserve the rows up front so labels remain stable even with queued chains.
    import sys
    sys.stderr.write("\n" * args.M + f"\033[{args.M}A")
    sys.stderr.flush()
    try:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=context,
            initializer=_init_worker,
            initargs=(output_lock, worker_counter, cpu_groups),
        ) as pool:
            futures = {pool.submit(_run_chain, m, args): m for m in range(args.M)}
            for future in as_completed(futures):
                m = futures[future]
                try:
                    results[m] = future.result()
                except Exception as exc:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(f"Chain {m + 1} failed (seed {args.seed + m}).") from exc
    finally:
        # Worker bars close at their own rows; put subsequent output below them.
        sys.stderr.write("\n" * args.M)
        sys.stderr.flush()

    # Explicit chain indexing above preserves the old order regardless of finish order.
    references, params, rates, run_times, sampling_times, eta_traces = zip(*results)
    references = tree_util.tree_map(lambda *xs: np.stack(xs, axis=0), *references)
    params = tree_util.tree_map(lambda *xs: np.stack(xs, axis=0), *params)
    eta_trace = {**eta_traces[0], "values": np.stack([trace["values"] for trace in eta_traces])}
    return references, params, np.stack(rates, axis=0), list(run_times), list(sampling_times), eta_trace


def _pack_object(value):
    """Store a structured Python value as one NPZ object without coercing it."""
    import numpy as np
    packed = np.empty((), dtype=object)
    packed[()] = value
    return packed


def _serialise_reference(reference_history):
    """Convert a concrete reference NamedTuple to a stable, plain mapping."""
    return {"type": type(reference_history).__name__, **reference_history._asdict()}


def main():
    import numpy as np

    args = parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    
    cpus = _available_cpus()
    workers = min(args.M, args.workers or len(cpus), len(cpus))
    cpu_groups = [cpus[i::workers] for i in range(workers)]
    dataset, init_params, kernel_name, backward_mode, _, config = _setup(args)

    if init_params:
        print(init_params)

    print(f"""
========================
Configuration
    - total trades:      {dataset.data[0].shape[0]}
    - total bonds:       {dataset.D}
    - kernel:            {kernel_name}
    - backward mode:     {backward_mode}
    - thin:              {config.thin}
    - saved paths:       {config.saved_paths if config.saved_paths is not None else "all"}
    - chains:            {args.M}
    - parallel workers:  {workers}
    - CPUs per worker:   {[len(group) for group in cpu_groups]}
========================
""", flush=True)

    references, params, replacement_rates, run_times, sampling_times, eta_trace = experiment(args, workers, cpu_groups)

    observation_mode = "fixed" if args.posterior_results is not None else "infer"
    experiment_name = (
        f"{kernel_name},N={args.N},s={args.samples},b={args.burnin},"
        f"seed={args.seed},backward={backward_mode},Ralpha={observation_mode}"
    )
    dirpath = args.root.expanduser().resolve() / "results" / experiment_name
    dirpath.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dirpath / "data.npz",
        references=_pack_object(_serialise_reference(references)),
        eta_trace=_pack_object(eta_trace),
        params=params,
        replacement_rates=replacement_rates,
        dataset=dataset,
        config=_pack_object(asdict(config)),
        run_seconds=run_times,
        sampling_seconds=sampling_times,
    )
    print(f"Saved results to: {dirpath}", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
