"""Plot one TRACE experiment, preserving the supplied analysis.py diagnostics.

Usage (from experiments/trace, in the environment used to save the experiment):
    python analysis.py --experiment results/EXPERIMENT

CSV defaults: files/bond_mapping.csv and files/trace_masterfile.csv.
Plots are saved inside EXPERIMENT/plots.
All saved values are assumed to be in their original units; no standardisation
metadata or inverse transformations are used.
"""
import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True,
                        help="Experiment directory or data.npz.")
    parser.add_argument("--bond-mapping", type=Path, default=Path("files/bond_mapping.csv"))
    parser.add_argument("--master", "--trace-masterfile", dest="master", type=Path,
                        default=Path("files/trace_masterfile.csv"))
    parser.add_argument("--credible-mass", type=float, default=0.9)
    parser.add_argument("--trace-start", type=int, default=None,
                        help="First Gibbs iteration shown in parameter traces; summaries are unaffected.")
    args = parser.parse_args()
    if not 0 < args.credible_mass < 1:
        parser.error("--credible-mass must be between 0 and 1.")
    return args


def saved_mapping(value):
    if isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.item()
    if isinstance(value, dict):
        return value
    if hasattr(value, "_asdict"):
        return value._asdict()
    return vars(value)


def field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def load_bond_labels(mapping_path, master_path, dimension):
    """Use clean.py's bond_idx/CUSIP mapping and latest master record per CUSIP."""
    def read_csv(path):
        frame = pd.read_csv(path, dtype="string")
        frame.columns = frame.columns.str.strip().str.lower()
        for column in frame:
            frame[column] = frame[column].str.strip().replace("", pd.NA)
        return frame

    bonds = read_csv(mapping_path)
    bonds["bond_idx"] = pd.to_numeric(bonds["bond_idx"], errors="raise").astype(int)
    if bonds["bond_idx"].duplicated().any():
        raise ValueError("Duplicate bond_idx in bond mapping.")
    if "sym_cd" not in bonds:
        master = read_csv(master_path)
        bonds["cusip_id"] = bonds["cusip_id"].str.upper()
        master["cusip_id"] = master["cusip_id"].str.upper()
        master["_end_date"] = pd.to_datetime(master["enddt"], errors="coerce")
        master = master.sort_values(
            "_end_date", na_position="first", kind="stable"
        ).drop_duplicates("cusip_id", keep="last")
        bonds = bonds.merge(master[["cusip_id", "sym_cd"]], on="cusip_id",
                            how="left", validate="many_to_one")
    labels = bonds.set_index("bond_idx")["sym_cd"].reindex(range(dimension))
    if labels.isna().any():
        raise ValueError("Missing sym_cd for experiment bond indices; check bond mapping/master.")
    return labels.tolist()


def dimension_labels(size):
    return bond_labels if size == len(bond_labels) else np.arange(size)


def label_matrix_axes(ax, shape):
    ax.set_xticks(np.arange(shape[1]), dimension_labels(shape[1]), rotation=90)
    ax.set_yticks(np.arange(shape[0]), dimension_labels(shape[0]))


def observation_times(dataset, count):
    # Same time coordinates and fallback as analysis_compare.py.
    for key in ("times", "ts", "timestamps"):
        value = field(dataset, key)
        if value is not None:
            value = np.asarray(value, dtype=float)
            if value.shape == (count,) and np.all(np.isfinite(value)) and np.all(np.diff(value) >= 0):
                return value, "Time (days)"
    value = field(dataset, "dts")
    if value is not None:
        value = np.asarray(value, dtype=float).reshape(-1)
        if np.all(np.isfinite(value)) and np.all(value >= 0):
            if len(value) == count - 1:
                return np.r_[0.0, np.cumsum(value)], "Time (days)"
            if len(value) == count:
                return np.cumsum(value), "Time (days)"
    return np.arange(count), "Observation index"


def get_pcs(precision):
    """Partial correlations, preserving any chain/draw batch dimensions."""
    diagonal = np.diagonal(precision, axis1=-2, axis2=-1)
    if np.any(diagonal <= 0):
        raise ValueError("Precision matrix must have positive diagonal entries.")
    pcs = -precision / np.sqrt(diagonal[..., :, None] * diagonal[..., None, :])
    indices = np.arange(pcs.shape[-1])
    pcs[..., indices, indices] = 1.0
    return pcs


def print_selected_pcs_table(posterior_pcs, labels):
    """Print selected H partial correlations, pooling post-burn-in chain/draw axes."""
    posterior_mean = posterior_pcs.mean(axis=(0, 1))
    posterior_sd = posterior_pcs.std(axis=(0, 1))
    bond_indices = {label: index for index, label in enumerate(labels)}
    groups = (
        ("Within-issuer relationships", (
            ("CVX6147547", "CVX6147324"),
            ("XOM4218990", "XOM4871940"),
            ("F6275376", "F6336415"),
            ("NVDA5203204", "NVDA5203205"),
            ("VZ6231141", "VZ6231139"),
        )),
        ("Cross-issuer relationships", (
            ("AAPL5584758", "VZ6231139"),
            ("BAC3742545", "DAL4622961"),
            ("NVDA5203204", "F5885604"),
        )),
    )
    missing = sorted({
        bond for _, pairs in groups for pair in pairs for bond in pair
        if bond not in bond_indices
    })
    if missing:
        print("Selected PC table: -- denotes a bond absent from this experiment: "
              + ", ".join(missing))

    print(r"""
\begin{table}[htbp]
    \centering
    \small
    \setlength{\tabcolsep}{20pt}
    \renewcommand{\arraystretch}{1.15}
    \begin{tabular}{@{}llc@{}}
        \hline
        Bond 1 & Bond 2 & Mean $\pm$ SD \\
        \hline""")
    for title, pairs in groups:
        print(r"        \multicolumn{3}{@{}l}{\textit{" + title + r"}} \\")
        for bond1, bond2 in pairs:
            value = "--"
            if bond1 in bond_indices and bond2 in bond_indices:
                i, j = bond_indices[bond1], bond_indices[bond2]
                value = rf"${posterior_mean[i, j]:.3f} \pm {posterior_sd[i, j]:.3f}$"
            print(rf"        \texttt{{{bond1}}} & \texttt{{{bond2}}} & {value} \\")
        print(r"        \hline")
    print(r"""    \end{tabular}
    \caption{Selected posterior partial correlations between
    latent mid-YtB increments, conditional on
    the increments of all other included bonds. Entries report
    posterior means $\pm$ posterior standard deviations.}
    \label{tab:trace-selected-pcs}
\end{table}
""")


def plot_traces(name, history, iterations, plotpath, burnin, thin, truth=None, lower_triangle=False, exclude_diagonal=False, trace_start=None):
    """Plot retained samples against their actual Gibbs iteration numbers."""
    history = np.asarray(history)
    iterations = np.asarray(iterations)
    if history.shape[1] != iterations.size:
        raise ValueError(
            f"{name} history has {history.shape[1]} entries but received "
            f"{iterations.size} iteration indices."
        )

    if trace_start is not None:
        keep = iterations >= trace_start
        if not np.any(keep):
            raise ValueError(f"{name}: no trace samples at or after iteration {trace_start}.")
        history = history[:, keep]
        iterations = iterations[keep]

    parameter_shape = history.shape[2:]

    if len(parameter_shape) == 0:
        fig, axes = plt.subplots(1, 1)
        axes = np.asarray([[axes]])
        indices = [(0, 0, ())]
    elif len(parameter_shape) == 1:
        fig, axes = plt.subplots(parameter_shape[0], 1, figsize=(7, 2.5 * parameter_shape[0]), squeeze=False)
        indices = [(i, 0, (i,)) for i in range(parameter_shape[0])]
    elif len(parameter_shape) == 2:
        fig, axes = plt.subplots(*parameter_shape, figsize=(3.8 * parameter_shape[1], 2.8 * parameter_shape[0]), squeeze=False)
        indices = [(i, j, (i, j)) for i in range(parameter_shape[0]) for j in range(parameter_shape[1])]
    else:
        raise ValueError(f"{name} must be scalar, vector, or matrix-valued; got shape {parameter_shape}.")

    visible = [(i, j, index) for i, j, index in indices
               if not (len(index) == 2 and
                       ((lower_triangle and j > i) or (exclude_diagonal and i == j)))]
    values = [history[(slice(None), slice(None)) + index].ravel()
              for _, _, index in visible]
    if truth is not None:
        values += [np.atleast_1d(np.asarray(truth)[index]) for _, _, index in visible]
    finite = np.concatenate(values) if values else np.array([])
    finite = finite[np.isfinite(finite)]
    limits = None
    if finite.size:
        lo, hi = finite.min(), finite.max()
        pad = 0.05 * (hi - lo) if hi > lo else 0.05 * max(abs(lo), 1.0)
        limits = (lo - pad, hi + pad)

    for i, j, index in indices:
        ax = axes[i, j]
        if (i, j, index) not in visible:
            ax.axis("off")
            continue

        for chain in range(history.shape[0]):
            ax.plot(
                iterations,
                history[(chain, slice(None)) + index],
                marker="o" if thin > 1 else None,
                markersize=1,
                linewidth=0.8,
                label=f"Chain {chain + 1}",
            )
        if visible and (i, j, index) == visible[0] and history.shape[0] > 1:
            ax.legend(fontsize=7)
        if truth is not None:
            ax.axhline(np.asarray(truth)[index], linestyle=":", color="red")
        ax.axvline(burnin, linestyle="--", color="black")
        suffix = "".join(f"[{dimension_labels(parameter_shape[axis])[value]}]"
                         for axis, value in enumerate(index))
        title = (f"{name}\n{dimension_labels(parameter_shape[0])[i]} /\n"
                 f"{dimension_labels(parameter_shape[1])[j]}"
                 if len(index) == 2 else f"{name}{suffix}")
        ax.set_title(title, fontsize=9, pad=6)
        if limits is not None:
            ax.set_ylim(*limits)
        ax.set_xlabel("Gibbs iteration")

    retention_text = (
        "Unthinned history"
        if thin == 1
        else f"Retained every {thin} Gibbs iterations"
    )
    cutoff_text = "" if trace_start is None else f"; shown from iteration {trace_start}"
    fig.suptitle(f"{name} traces — {retention_text}{cutoff_text}")

    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.0, w_pad=2.0)
    fig.savefig(f"{plotpath}/{name}_traces.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_posterior_summary(name, history, truth, posterior_selector, plotpath):
    """Plot posterior means, alongside true values when available."""
    posterior_mean = history[:, posterior_selector].mean(axis=(0, 1))
    if name == "R" or name == "alpha":
        print(f"Posterior {name}:")
        print(posterior_mean)
    
    if truth is not None:
        truth = np.asarray(truth)
        # print(f"{name} absolute error:", np.abs(posterior_mean - truth).sum())

    if posterior_mean.ndim == 0:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        labels = [f"Posterior mean {name}"]
        values = [posterior_mean.item()]
        if truth is not None:
            labels.insert(0, f"True {name}")
            values.insert(0, truth.item())
        ax.bar(labels, values)
        ax.set_ylabel(f"{name} value")
        fig.tight_layout()
        fig.savefig(f"{plotpath}/{name}_summary.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    summaries = [(posterior_mean, f"Posterior mean {name}")]
    if truth is not None:
        summaries.insert(0, (truth, f"True {name}"))
    scale = max(np.max(np.abs(value)) for value, _ in summaries)

    if posterior_mean.ndim == 1:
        fig = plt.figure(figsize=(12, 3.5), constrained_layout=True)
        grid = fig.add_gridspec(2, len(summaries), height_ratios=(1.0, 0.12))
        axes = [fig.add_subplot(grid[0, i]) for i in range(len(summaries))]
        colourbar_axis = fig.add_subplot(grid[1, :])
        for ax, (value, title) in zip(axes, summaries):
            value = np.atleast_2d(value)
            image = ax.imshow(value, cmap="coolwarm", vmin=-scale, vmax=scale, interpolation="nearest", aspect="auto")
            ax.set_title(title)
            ax.set_xlabel("Component")
            ax.set_xticks(np.arange(value.shape[1]), dimension_labels(value.shape[1]), rotation=90)
            ax.set_yticks([])
        fig.colorbar(image, cax=colourbar_axis, orientation="horizontal").set_label(f"{name} value")
    elif posterior_mean.ndim == 2:
        fig, axes = plt.subplots(
            1, len(summaries), figsize=(6 * len(summaries), 5),
            layout="compressed", squeeze=False,
        )
        axes = axes.ravel().tolist()
        for ax, (value, title) in zip(axes, summaries):
            image = ax.imshow(value, cmap="coolwarm", vmin=-scale, vmax=scale, interpolation="nearest")
            ax.set_title(title)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")
            label_matrix_axes(ax, value.shape)
        fig.colorbar(image, ax=axes, pad=0.02, fraction=0.046).set_label(f"{name} value")
    else:
        raise ValueError(f"{name} must be scalar, vector, or matrix-valued; got shape {posterior_mean.shape}.")

    fig.savefig(f"{plotpath}/{name}_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_covariance_diagnostics(name, history, truth, posterior_selector, plotpath):
    """Plot precision and partial-correlation summaries for a covariance parameter."""
    precision_hist = np.linalg.inv(history)
    diagnostics = [
        ("precision", None if truth is None else np.linalg.inv(truth), precision_hist[:, posterior_selector].mean(axis=(0, 1)), "precision value"),
        ("pcs", None if truth is None else get_pcs(np.linalg.inv(truth)), get_pcs(precision_hist[:, posterior_selector]).mean(axis=(0, 1)), "partial correlation"),
    ]

    for label, true_value, posterior_value, colourbar_label in diagnostics:
        summaries = [(posterior_value, f"Posterior mean {label} {name}")]
        if true_value is not None:
            summaries.insert(0, (true_value, f"True {label} {name}"))
        fig, axes = plt.subplots(
            1, len(summaries), figsize=(6 * len(summaries), 5),
            layout="compressed", squeeze=False,
        )
        axes = axes.ravel().tolist()
        # if label == "pcs":
        #     summaries = [(np.ma.array(value, mask=np.triu(np.ones(value.shape, dtype=bool))), title)
        #                  for value, title in summaries]
        scale = max((float(np.ma.max(np.abs(value))) for value, _ in summaries
                     if np.ma.count(value)), default=1.0)
        scale = max(scale, np.finfo(float).eps)
        for ax, (value, title) in zip(axes, summaries):
            image = ax.imshow(value, cmap="coolwarm", vmin=-scale, vmax=scale, interpolation="nearest")
            ax.set_title(title)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")
            label_matrix_axes(ax, value.shape)
        fig.colorbar(image, ax=axes, pad=0.02, fraction=0.046).set_label(colourbar_label)
        fig.savefig(f"{plotpath}/{label}_{name}_heatmaps.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    global bond_labels
    args = parse_args()
    supplied = args.experiment.expanduser().resolve()
    dirpath = supplied.parent if supplied.suffix == ".npz" else supplied
    datapath = supplied if supplied.suffix == ".npz" else supplied / "data.npz"
    if not os.path.exists(datapath):
        raise FileNotFoundError(f"Could not find saved data at {datapath}")

    plotpath = f"{dirpath}/plots"
    os.makedirs(plotpath, exist_ok=True)
    results = np.load(datapath, allow_pickle=True)
    print(f"Loaded results from: {dirpath}")

    saved_config = results["config"].item()
    if not isinstance(saved_config, dict):
        saved_config = vars(saved_config)

    thin = int(saved_config["thin"])
    saved_paths = saved_config["saved_paths"]
    burnin = int(saved_config["burnin"])
    samples = int(saved_config["samples"])
    if thin < 1:
        raise ValueError(f"Saved thin value must be positive; got {thin}.")

    num_retained_iterations = (burnin + samples - 1) // thin + 1
    retained_iterations = np.arange(num_retained_iterations, dtype=int) * thin
    parameter_iterations = np.concatenate((np.array([-1]), retained_iterations))
    posterior_parameter_mask = parameter_iterations >= burnin

    print(f"History thinning: every {thin} Gibbs iteration(s)")
    print(f"Saved path limit: {saved_paths}")
    print(
        f"Retained Gibbs iterations: {retained_iterations[0]} to "
        f"{retained_iterations[-1]} ({retained_iterations.size} values)"
    )

    reference_history = saved_mapping(results["references"])
    indices = reference_history.get("ancestors")
    reference_particle_indices = None if indices is None else np.asarray(indices)

    saved_truth = results["true_params"].item() if "true_params" in results.files else None
    true_params = {} if saved_truth is None else saved_mapping(saved_truth)
    param_hist = results["params"].item()
    sample_hist = tuple(np.asarray(value) for value in reference_history["trajectory"])
    dataset = results["dataset"].item()
    true_xs = field(dataset, "states")
    param_hist = {name: np.asarray(value) for name, value in param_hist.items()}
    if param_hist["H"].ndim != 4:
        raise ValueError("Expected H history (chain,draw,D,D).")
    D = param_hist["H"].shape[-1]
    bond_labels = load_bond_labels(args.bond_mapping, args.master, D)
    num_chains = param_hist["H"].shape[0]
    if num_chains < 1:
        raise ValueError("No chains were saved.")
    print(f"Loaded {num_chains} chain(s)")
    for name, value in param_hist.items():
        if value.shape[:2] != (num_chains, parameter_iterations.size):
            raise ValueError(f"{name}: expected leading shape {(num_chains, parameter_iterations.size)}, got {value.shape}.")
    num_reference_paths = np.asarray(sample_hist[0]).shape[1]
    for value in sample_hist:
        if value.ndim != 4 or value.shape[:2] != (num_chains, num_reference_paths):
            raise ValueError(f"Expected trajectory (chain,path,time,D), got {value.shape}.")
    full_reference_iterations = parameter_iterations
    expected_reference_paths = (
        full_reference_iterations.size
        if saved_paths is None
        else min(int(saved_paths), full_reference_iterations.size)
    )
    if num_reference_paths != expected_reference_paths:
        raise ValueError(
            "Reference-history length does not agree with saved_paths: found "
            f"{num_reference_paths}, expected {expected_reference_paths}."
        )
    if num_reference_paths > full_reference_iterations.size:
        raise ValueError(
            f"Reference history contains {num_reference_paths} paths, exceeding "
            f"the {full_reference_iterations.size} paths implied by the config."
        )
    reference_iterations = full_reference_iterations[-num_reference_paths:]
    posterior_reference_mask = reference_iterations >= burnin
    if not np.any(posterior_parameter_mask):
        raise ValueError("No retained parameter samples fall after burn-in.")
    if not np.any(posterior_reference_mask):
        raise ValueError("No retained reference paths fall after burn-in.")


    ##########################
    #       Plot params      #
    ##########################
    # All parameter histories are already in their original units.
    parameter_histories = param_hist

    parameter_groups = {
        "beta": "H", "llambda": "H", "nu": "H", "tau": "H", "xi": "H",
        "log_A": "A", "log_psi": "psi", "log_alpha": "alpha",
    }
    for name, history in parameter_histories.items():
        parameter_plotpath = f"{plotpath}/{parameter_groups.get(name, name)}"
        os.makedirs(parameter_plotpath, exist_ok=True)
        truth = true_params.get(name)
        if truth is None and name in ("log_A", "log_psi", "log_alpha"):
            base_name = name.removeprefix("log_")
            base_truth = true_params.get(base_name)
            if base_truth is not None:
                base_truth = np.asarray(base_truth)
                truth = np.log(np.diag(base_truth) if name == "log_A" else base_truth)
        is_symmetric = name in ("H", "H0", "R", "Q", "Q0", "A", "llambda", "nu")
        plot_traces(
            name,
            history,
            parameter_iterations,
            parameter_plotpath,
            burnin,
            thin,
            truth,
            lower_triangle=is_symmetric,
            trace_start=args.trace_start,
        )
        plot_posterior_summary(name, history, truth, posterior_parameter_mask, parameter_plotpath)

        if name == "R":
            plot_traces(
                "log_R",
                np.log(np.diagonal(history, axis1=-2, axis2=-1)),
                parameter_iterations,
                parameter_plotpath,
                burnin,
                thin,
                truth=None if truth is None else np.log(np.diag(truth)),
                trace_start=args.trace_start,
            )

        if name in ("H", "H0"):
            plot_covariance_diagnostics(name, history, truth, posterior_parameter_mask, parameter_plotpath)

        if name == "H":
            posterior_pcs = get_pcs(
                np.linalg.inv(history[:, posterior_parameter_mask])
            )
            posterior_mean_pcs = posterior_pcs.mean(axis=(0, 1))
            pd.DataFrame(
                posterior_mean_pcs, index=bond_labels, columns=bond_labels,
            ).rename_axis("bond").to_csv(f"{parameter_plotpath}/pcs_H_posterior_mean.csv")

            # Print the selected posterior means and SDs as a ready-to-paste LaTeX table.
            print_selected_pcs_table(posterior_pcs, bond_labels)

            plot_traces(
                "pcs_H",
                get_pcs(np.linalg.inv(history)),
                parameter_iterations,
                parameter_plotpath,
                burnin,
                thin,
                None if truth is None else get_pcs(np.linalg.inv(truth)),
                lower_triangle=True,
                exclude_diagonal=True,
                trace_start=args.trace_start,
            )


    #################################
    #       plot trajectories       #
    #################################
    sample_zs, sample_etas = sample_hist
    true_zs, true_etas = (None, None) if true_xs is None else true_xs
    posterior_zs = sample_zs[:, posterior_reference_mask]
    posterior_etas = sample_etas[:, posterior_reference_mask]
    z_plotpath = f"{plotpath}/zs"
    eta_plotpath = f"{plotpath}/etas"
    os.makedirs(z_plotpath, exist_ok=True)
    os.makedirs(eta_plotpath, exist_ok=True)

    # analysis_compare.py's pointwise intervals, mean, truth, event markers and D2D bars.
    times, time_label = observation_times(dataset, sample_zs.shape[2])
    obs, bond_indices, events = (np.asarray(value) for value in field(dataset, "data"))
    if obs.shape != times.shape or bond_indices.shape != obs.shape or events.shape != obs.shape:
        raise ValueError("Observation arrays do not align with latent-state times.")
    # Observations and latent trajectories already share their original units.
    colour = {"RB_CSMC": "#0072B2", "CSMC": "#D55E00", "GUEANT": "#009E73"}.get(dirpath.name.split(",")[0].removeprefix("kernel="), "#0072B2")
    event_styles = {0: ("v", "#CC79A7", "D2C: Buy"),
                    1: ("^", "#E69F00", "D2C: Sell"),
                    2: ("s", "#777777", "D2D")}
    alpha = true_params.get("alpha")
    if alpha is None and "alpha" in parameter_histories:
        alpha = parameter_histories["alpha"][:, posterior_parameter_mask].mean(axis=(0, 1))
    elif alpha is None and "log_alpha" in parameter_histories:
        alpha = np.exp(parameter_histories["log_alpha"][:, posterior_parameter_mask]).mean(axis=(0, 1))

    for d in range(D):
        for name, samples, truth, state_plotpath in [
            ("z", posterior_zs, None if true_zs is None else np.asarray(true_zs)[:, d], z_plotpath),
            ("eta", posterior_etas, None if true_etas is None else np.asarray(true_etas)[:, d], eta_plotpath),
        ]:
            draws = samples[..., d].reshape(-1, samples.shape[2])
            mean = draws.mean(axis=0)
            symbol = "η" if name == "eta" else "z"
            fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
            lower = (1 - args.credible_mass) / 2
            lo, hi = np.quantile(draws, [lower, 1 - lower], axis=0)
            ax.fill_between(times, lo, hi, color=colour, alpha=0.18,
                            label=f"{100 * args.credible_mass:g}% pointwise interval")
            if truth is not None:
                ax.plot(times, truth, color="black", linestyle="--", linewidth=0.65, label=f"True {symbol}")
            ax.plot(times, mean, color=colour, linewidth=0.9, label=f"Posterior mean {symbol}")
            # Trades are yield observations, so they belong on eta's axis, not z's.
            if name == "eta":
                for event in sorted(np.unique(events[bond_indices == d])):
                    mask = (bond_indices == d) & (events == event)
                    marker, event_colour, label = event_styles.get(int(event), ("o", "0.4", f"Observation type {event}"))
                    if event == 2 and alpha is not None:
                        alpha_array = np.asarray(alpha)
                        alpha_d = float(alpha_array) if alpha_array.ndim == 0 else float(alpha_array[d])
                        ax.errorbar(times[mask], obs[mask], yerr=alpha_d, fmt=marker, markersize=2,
                                    elinewidth=0.8, color=event_colour, alpha=0.9, label=label)
                    else:
                        ax.scatter(times[mask], obs[mask], marker=marker, s=16, color=event_colour, alpha=0.9, label=label)
            ax.set_xlabel(time_label)
            ax.set_ylabel(f"{symbol}, {bond_labels[d]}")
            ax.set_title(f"{symbol} inference — {bond_labels[d]}", loc="left", fontsize=10)
            ax.grid(alpha=0.18)
            ax.text(0.99, 0.98, f"{len(draws)} retained paths", ha="right", va="top", transform=ax.transAxes, fontsize=8)
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, loc="lower left", fontsize=7, ncol=2)
            fig.savefig(f"{state_plotpath}/{name}_inference_d={d}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
            if truth is not None:
                print(f"{name}[{bond_labels[d]}] posterior mean RMSE:", np.sqrt(np.mean((mean - truth) ** 2)))


    ####################################
    #       plot replacement rate      #
    ####################################
    replacement_rates = np.asarray(results["replacement_rates"])
    if replacement_rates.ndim != 3 or replacement_rates.shape[0] != num_chains:
        raise ValueError("Expected replacement rates (chain,iteration,time).")
    if replacement_rates.shape[1] != retained_iterations.size:
        raise ValueError(
            "Replacement-rate history does not agree with the saved thinning "
            f"configuration: found {replacement_rates.shape[1]}, expected "
            f"{retained_iterations.size}."
        )
    posterior_replacement_mask = retained_iterations >= burnin
    posterior_replacement_rates = replacement_rates[:, posterior_replacement_mask]
    mean_replacement_rate = replacement_rates.mean(axis=2)

    plt.figure()
    for chain in range(num_chains):
        plt.plot(
            retained_iterations,
            mean_replacement_rate[chain],
            marker="o" if thin > 1 else None,
            markersize=2.5,
            linewidth=0.8,
            label=f"Chain {chain + 1}",
        )
    if num_chains > 1:
        plt.legend(fontsize=7)
    plt.axvline(burnin, linestyle="--", color="black")
    plt.xlabel("Gibbs iteration")
    plt.ylabel("Mean replacement rate")
    plt.ylim(0.0, 1.0)
    plt.title(f"Retained every {thin} Gibbs iteration(s)")
    plt.tight_layout()
    plt.savefig(f"{plotpath}/replacement_rate_trace.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 5))
    half_width = thin / 2
    image = plt.imshow(
        replacement_rates.mean(axis=0).T,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        extent=(
            retained_iterations[0] - half_width,
            retained_iterations[-1] + half_width,
            -0.5,
            replacement_rates.shape[2] - 0.5,
        ),
    )
    plt.axvline(burnin, linestyle="--", color="white")
    plt.xlabel("Gibbs iteration")
    plt.ylabel("State time")
    plt.title(f"Mean across {num_chains} chains; retained every {thin} iteration(s)")
    plt.colorbar(image).set_label("Replacement rate")
    plt.tight_layout()
    plt.savefig(f"{plotpath}/replacement_rate_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(posterior_replacement_rates.mean(axis=(0, 1)), color="black")
    plt.xlabel("State time")
    plt.ylabel("Posterior mean replacement rate")
    plt.ylim(0.0, 1.0)
    plt.tight_layout()
    plt.savefig(f"{plotpath}/replacement_rate_by_time.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Posterior mean replacement rate:", posterior_replacement_rates.mean())


    #########################################
    #       selected particle indices       #
    #########################################
    if reference_particle_indices is not None:
        if reference_particle_indices.shape != (num_chains, reference_iterations.size, sample_zs.shape[2]):
            raise ValueError("Expected particle-index history (chain,path,time).")
        for chain in range(num_chains):
            plt.figure(figsize=(10, 5))
            half_width = thin / 2
            plt.imshow(
                reference_particle_indices[chain].T,
                aspect="auto", origin="lower", cmap="turbo", interpolation="nearest",
                extent=(reference_iterations[0] - half_width,
                        reference_iterations[-1] + half_width,
                        -0.5, reference_particle_indices.shape[2] - 0.5),
            )
            plt.axvline(burnin, linestyle="--", color="white")
            plt.xlabel("Gibbs iteration")
            plt.ylabel("State time")
            plt.title(f"Chain {chain + 1}; latest {reference_iterations.size} retained paths")
            plt.colorbar().set_label("Selected particle index")
            plt.tight_layout()
            filename = "reference_particle_indices.png" if num_chains == 1 else f"reference_particle_indices_chain={chain + 1}.png"
            plt.savefig(f"{plotpath}/{filename}", dpi=200, bbox_inches="tight")
            plt.close()
    results.close()


if __name__ == "__main__":
    main()
