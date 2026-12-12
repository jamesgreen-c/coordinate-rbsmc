"""Particle Gibbs training loop."""
from dataclasses import dataclass
from typing import Union, Tuple
from tqdm import tqdm
from time import perf_counter

import numpy as np

import jax
import jax.random as jr
from jax import Array, tree_util

from rbsmc.smc import Reference, SMC
from rbsmc.bayesian.gibbs import Gibbs


@dataclass
class Config:
    """Particle Gibbs training configuration."""

    samples: int = 1000
    burnin: int = 1000
    seed: int = 0
    theta_steps: int = 1

    thin: int = 1
    saved_paths: int | None = None

    replacement_rate_window: int = 100
    debug: bool = False
    benchmark: bool = False

    def __post_init__(self):
        if isinstance(self.thin, bool) or self.thin < 1:
            raise ValueError("thin must be a positive integer.")

        if self.saved_paths is not None and (isinstance(self.saved_paths, bool) or self.saved_paths < 1):
            raise ValueError("saved_paths must be None or a positive integer.")

        if self.samples < 0:
            raise ValueError("samples must be non-negative.")

        if self.burnin < 0:
            raise ValueError("burnin must be non-negative.")

        if self.replacement_rate_window < 1:
            raise ValueError("replacement_rate_window must be a positive integer.")

        if (not isinstance(self.theta_steps, int) or self.theta_steps < 1):
            raise ValueError("theta_steps must be a positive integer.")


class ParticleGibbs:

    def __init__(
            self,
            smc: SMC,
            gibbs: Gibbs,
            config: Config,
        ):
        self.smc = smc
        self.gibbs = gibbs
        self.config = config

        self.thin = config.thin
        self.saved_paths = config.saved_paths

    def train_step(
            self,
            key,
            params,
            state: Reference,
            dts: Array,
            data: Union[Array, Tuple[Array]],
        ):
        """
        Runs a single stochastic EM/ECM training step.

        Parameters
        ----------
        key:      RNG.
        params:   Dictionary containing parameters for prior model.
        samples:  Cached reference path.
        data:     Observations.

        Returns
        -------
        """
        key_e, key_m = jr.split(key)

        # sample states
        state, aux = self.smc.sample(key_e, params, state, data)
        energy = 0 if self.config.debug else 0   # TODO? Not necessary

        # sample parameters
        new_params = self.gibbs.update(
            key_m, params, state.trajectory, dts, data, self.config.theta_steps
        )
        return energy, new_params, state, aux

    def run(
            self, data, dts: Array, hyperparams: dict, *,
            pbar_position: int = 0, pbar_desc: str | None = None,
            eta_trace_bonds: list[int] | None = None,
        ):
        """
        Runs Bayesian Inference.

        Parameters
        ----------
        data:         PyTree of observations with leaves of shape (T, *D), where 
                          - T is the number of time-steps
                          - *D is the arbitrary observation dimension
        dts:          The set of time-differentials between each observation time
        hyperparams:  Fixed / initial parameters required for prior initialisation
        pbar_position: Terminal row reserved for this chain's progress bar.
        pbar_desc:     Label displayed alongside the progress bar.
        eta_trace_bonds: Ordered zero-based bond indices to track, up to three.
        """
        data_leaf = tree_util.tree_leaves(data)[0]
        T = data_leaf.shape[0]
        total = self.config.burnin + self.config.samples

        train_step = self.train_step if self.config.debug else jax.jit(self.train_step)

        # initialisation
        key, sample_key, param_key = jr.split(jr.PRNGKey(self.config.seed), 3)
        self.params = self.gibbs.init(param_key, hyperparams)
        state = self.smc.init(sample_key, self.params, data)

        # optional benchmark
        if self.config.benchmark:
            costs = self.benchmark_steps(key, self.params, state, dts, data)
            print(costs)

        # initialise stores
        self.energies = np.empty(total, dtype=np.float32)
        self.elapsed_times = np.zeros(total + 1, dtype=np.float64)
        self._allocate_hist(state, self.params, T)
        self.eta_trace = None
        if eta_trace_bonds is not None:
            bond_indices = np.asarray(eta_trace_bonds)
            dimension = state.trajectory[1].shape[-1]
            if (
                bond_indices.ndim != 1 or not 1 <= bond_indices.size <= 3
                or bond_indices.dtype.kind not in "iu"
                or np.unique(bond_indices).size != bond_indices.size
                or np.any((bond_indices < 0) | (bond_indices >= dimension))
            ):
                raise ValueError(f"Select one to three distinct eta trace bond indices from 0 to {dimension - 1}.")
            steps = np.asarray(dts).reshape(-1)
            times = np.cumsum(steps, dtype=float)
            if steps.size == T - 1:
                times = np.r_[0.0, times]
            if times.size != T or not np.all(np.isfinite(times)) or np.any(steps < 0):
                times = np.arange(T)
            targets = times[0] + np.array([0.05, 0.50, 0.95])[:bond_indices.size] * (times[-1] - times[0])
            time_indices = np.abs(times[:, None] - targets).argmin(axis=0)
            iterations = np.arange(0, total, self.thin)
            self.eta_trace = {
                "bond_indices": bond_indices,
                "time_indices": time_indices,
                "iterations": iterations,
                "values": np.empty((iterations.size, bond_indices.size), dtype=state.trajectory[1].dtype),
            }

        # run
        with tqdm(
            range(total),
            desc=pbar_desc,
            position=pbar_position,
            leave=True,
            dynamic_ncols=True,
            mininterval=0.5,
        ) as pbar:
            for itr in pbar:
                key, subkey = jr.split(key)

                energy, self.params, state, aux = train_step(subkey, self.params, state, dts, data)
                jax.block_until_ready((self.params, state))

                # early stop under NaNs
                for name, value in self.params.items():
                    if np.isnan(np.asarray(value)).any():
                        message = f"NaN detected in parameter '{name}' at iteration {itr + 1}; stopping."
                        pbar.write(message)
                        raise FloatingPointError(message)

                # tracking
                energy_float = float(energy)
                self.energies[itr] = energy_float
                if self.config.debug:
                    pbar.set_postfix(loss=f"{energy_float:.3f}")  

                self.elapsed_times[itr + 1] = float(pbar.format_dict["elapsed"])
                replacement_rates = self._calculate_replacement_rate(aux["replaced"])

                # store a thinned array for memory constraints
                if itr % self.thin == 0:
                    store_idx = itr // self.thin
                    self._store_iteration(store_idx, state, self.params, replacement_rates)
                    if self.eta_trace is not None:
                        eta = state.trajectory[1]
                        self.eta_trace["values"][store_idx] = eta[time_indices, bond_indices]

        self._finalise_reference_hist()

        return self.reference_hist, self.param_hist, self.replacement_rates, self.elapsed_times

    def _allocate_hist(self, state, params, T):
        total = self.config.burnin + self.config.samples
        num_stored = 0 if total == 0 else (total - 1) // self.thin + 1

        self.param_hist = tree_util.tree_map(
            lambda x: np.empty((num_stored + 1,) + x.shape, dtype=np.asarray(x).dtype),
            params,
        )
        self.param_hist = tree_util.tree_map(
            lambda hist, x: self._set_hist_value(hist, 0, x),
            self.param_hist,
            params,
        )
        self.replacement_rates = np.empty((num_stored, T), dtype=np.float32)

        if self.saved_paths is None:
            self.reference_capacity = num_stored + 1
        else:
            self.reference_capacity = min(self.saved_paths, num_stored + 1)

        self.reference_hist = tree_util.tree_map(
            lambda x: np.empty((self.reference_capacity,) + x.shape, dtype=np.asarray(x).dtype),
            state,
        )
        self.reference_hist = tree_util.tree_map(
            lambda hist, x: self._set_hist_value(hist, 0, x),
            self.reference_hist,
            state,
        )
        self.reference_count = 1
        self.reference_position = 1 % self.reference_capacity

        # Sliding state used to calculate replacement-rate diagnostics.
        window = min(self.config.replacement_rate_window, max(total, 1))
        self.replaced_hist = np.zeros((window, T), dtype=bool)
        self.replaced_count = 0
        self.replaced_position = 0

    def _store_iteration(
            self,
            store_idx,
            state,
            params,
            replacement_rates,
        ):
        """
        Store one retained Gibbs iteration.

        Parameter-history index zero contains initialization, so retained
        Gibbs iteration `store_idx` is written to `store_idx + 1`.
        """
        param_hist_idx = store_idx + 1
        reference_idx = self.reference_position

        self.param_hist = tree_util.tree_map(
            lambda hist, x: self._set_hist_value(hist, param_hist_idx, x),
            self.param_hist,
            params,
        )

        self.replacement_rates[store_idx] = replacement_rates

        # references use a rolling circular buffer
        self.reference_hist = tree_util.tree_map(
            lambda hist, x: self._set_hist_value(hist, reference_idx, x),
            self.reference_hist,
            state,
        )
        self.reference_position = (self.reference_position + 1) % self.reference_capacity
        self.reference_count = min(self.reference_count + 1, self.reference_capacity)

    def _finalise_reference_hist(self):
        """
        Convert the circular trajectory buffer to chronological order.

        After wrapping, reference_position identifies the oldest retained
        trajectory. Reordering is performed only once, after sampling.
        """
        if self.reference_count < self.reference_capacity:
            order = np.arange(self.reference_count)
        else:
            order = (np.arange(self.reference_count) + self.reference_position) % self.reference_capacity

        self.reference_hist = tree_util.tree_map(lambda hist: hist[order], self.reference_hist)
        self.ancestor_hist = self.reference_hist.ancestors

    @staticmethod
    def _set_hist_value(hist, idx, value):
        hist[idx] = np.asarray(value)
        return hist

    def _calculate_replacement_rate(self, replaced):
        """Calculate replacement rates over a moving iteration window."""
        replaced = np.asarray(replaced, dtype=bool)

        self.replaced_hist[self.replaced_position] = replaced

        self.replaced_position = (self.replaced_position + 1) % self.replaced_hist.shape[0]
        self.replaced_count = min(self.replaced_count + 1, self.replaced_hist.shape[0])

        return self.replaced_hist[:self.replaced_count].mean(axis=0)

    def benchmark_steps(self, key, params, state, dts, data, repeats=20):
        """measure warmed CSMC and single parameter-sweep costs in seconds."""
        
        sample = jax.jit(self.smc.sample)
        update = jax.jit(lambda k, p, x, dt, y: self.gibbs.update(k, p, x, dt, y, self.config.theta_steps))

        jax.block_until_ready((params, state, dts, data))
        timings = []

        for itr in range(repeats + 2):
            key, sample_key, update_key = jr.split(key, 3)
            jax.block_until_ready((sample_key, update_key))

            start = perf_counter()
            state, aux = sample(sample_key, params, state, data)
            jax.block_until_ready((state, aux))
            smc_seconds = perf_counter() - start

            start = perf_counter()
            params = update(update_key, params, state.trajectory, dts, data)
            jax.block_until_ready(params)
            gibbs_seconds = perf_counter() - start

            # discard initial calls that may compile the functions.
            if itr >= 2:
                timings.append((smc_seconds, gibbs_seconds))

        smc_seconds, gibbs_seconds = np.median(timings, axis=0)
        return {
            "smc_seconds": float(smc_seconds),
            "gibbs_seconds": float(gibbs_seconds),
        }
