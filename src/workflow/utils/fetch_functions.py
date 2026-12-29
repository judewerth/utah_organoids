import os
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from matplotlib import pyplot as plt
import datajoint as dj
import statsmodels.formula.api as smf
import seaborn as sns
from patsy import dmatrix
from scipy.stats import norm
from matplotlib.patches import Patch

from element_array_ephys.ephys_no_curation import map_channel_to_electrode
from workflow.pipeline import frame, culture, ephys, analysis, mua, probe

import statsmodels.formula.api as smf
from typing import Dict, Any, List, Optional, Union

def get_mua_sessions_from_key(key):
    query = mua.MUASpikes.Channel & f"organoid_id = '{key['organoid_id']}'" & f"start_time BETWEEN '{key['start_time']}' AND '{key['end_time']}'"
    return query.fetch("KEY")

# fetch mua firing rate
def fetch_firing_rate(keys):
    rows = []
    for key in keys:

        mua_keys = get_mua_sessions_from_key(key)
        electrode_indices, spike_rates = (mua.MUASpikes.Channel * probe.ElectrodeConfig.Electrode & mua_keys).fetch("electrode", "spike_rate")

        analysis_electrodes = key["analysis_elec"]
        electrode_spike_rates = np.array([np.mean(spike_rates[electrode_indices == elec]) for elec in analysis_electrodes])

        rows.append(
            {
                "frame_key": key,
                "electrode_indices": analysis_electrodes,
                "spike_rates (num elec)": electrode_spike_rates
            }
        )
    
    df = pd.DataFrame(rows)
    return df

def fetch_isi(keys, min_isi=2, max_isi=100, min_values=10):

    rows = []
    for key in keys:

        fs = (mua.MUASpikes & key).fetch("fs")
        if len(set(fs)) > 1:
            raise ValueError(
                f"Multiple sampling rates found for the {key}"
            )
        else:
            fs = fs[0]

        mua_keys = get_mua_sessions_from_key(key)
        electrode_indices, spike_indices, start_times = (mua.MUASpikes.Channel * probe.ElectrodeConfig.Electrode & mua_keys).fetch("electrode", "spike_indices", "start_time")

        # convert spike indices to spike times in seconds (relative to session start time)
        spike_times = ((spike_indices / fs) + (start_times - key['start_time']).astype("timedelta64[s]").astype(int)) * 1000 # convert to ms

        electrode_isis = []
        enough_isis = []
        analysis_electrodes = key["analysis_elec"]
        for elec in analysis_electrodes:
            electrode_spikes = np.sort(np.concatenate(spike_times[electrode_indices == elec]))
            isis = np.diff(electrode_spikes)
            
            isi_counts, bins = np.histogram(isis, bins=np.arange(min_isi, max_isi + 1))
            electrode_isis.append(isi_counts)
            enough_isis.append(np.sum(isi_counts) >= min_values)


        # filter out electrodes with insufficient ISI counts
        analysis_electrodes = [elec for elec, enough in zip(analysis_electrodes, enough_isis) if enough]
        electrode_isis = [isi for isi, enough in zip(electrode_isis, enough_isis) if enough]

        rows.append(
            {
                "frame_key": key,
                "electrode_indices": analysis_electrodes,
                "isi_bins": bins,
                "isi_counts (num elec x num bins - 1)": np.array(electrode_isis),
            }
        )

    df = pd.DataFrame(rows)
    return df

def fetch_burst_metrics(keys, burst_height_threshold=0, max_burst_interval=60):

    rows = []
    for key in keys:

        num_elec_inside = (culture.OrganoidImplantationImage & {"organoid_id": key["organoid_id"]}).fetch1("num_electrodes_inside")
        
        start_time, end_time, burst_indices, burst_peak_heights, burst_bounds, burst_spike_arrays, burst_weighted_sttc = (
            mua.PopulationBursts & key
            ).fetch1("start_time", "end_time", "burst_indices", "burst_peak_heights", "burst_bounds", "burst_spike_array", "weighted_sttc")

        valid_burst_mask = burst_peak_heights >= burst_height_threshold

        # burst rate
        burst_rate = np.sum(burst_peak_heights >= burst_height_threshold) / ((end_time - start_time).total_seconds() / 60)

        # inter-burst interval
        inter_burst_intervals = (np.diff(burst_indices[burst_peak_heights >= burst_height_threshold]) / 1000)
        inter_burst_intervals = inter_burst_intervals[inter_burst_intervals <= max_burst_interval]

        # burst peak heights
        burst_peak_heights = burst_peak_heights[valid_burst_mask]

        # burst durations
        burst_durations = np.diff(burst_bounds[valid_burst_mask], axis=1).flatten()

        # % active electrodes
        percent_active_electrodes = np.sum(np.sum(burst_spike_arrays[valid_burst_mask], axis=2) > 0, axis=1) / num_elec_inside * 100

        # burst correlation (weighted sttc)
        burst_correlation = burst_weighted_sttc[valid_burst_mask]

        rows.append(
            {
                "frame_key": key,
                "burst_indices": np.arange(sum(valid_burst_mask)),
                "burst_rate": burst_rate,
                "inter_burst_intervals (num bursts - 1)": inter_burst_intervals,
                "burst_peak_heights (num bursts)": burst_peak_heights,
                "burst_durations (num bursts)": burst_durations,
                "percent_active_electrodes (num bursts)": percent_active_electrodes,
                "burst_correlation (num bursts)": burst_correlation,
            }
        )
    
    df = pd.DataFrame(rows)
    return df

def fetch_band_power(keys):

    # get frequency band names
    frequency_bands = analysis.SpectralBand.fetch("band_name", order_by="lower_freq")

    rows = []
    for key in keys:
        
        analysis_electrodes = key["analysis_elec"]
        if len(analysis_electrodes) > 0:
            if len(analysis_electrodes) > 1:
                band_names, band_powers = (analysis.LFPSpectrogram.ChannelPower & key & f"electrode IN {tuple(analysis_electrodes)}"
                                                            ).fetch("band_name", "mean_power", order_by="electrode")
            else:
                band_names, band_powers = (analysis.LFPSpectrogram.ChannelPower & key & f"electrode = '{analysis_electrodes[0]}'"
                                                            ).fetch("band_name", "mean_power", order_by="electrode")
            
            power_array = np.array([band_powers[band_names == band_name] for band_name in frequency_bands]) # num bands x num electrodes inside
        else:
            power_array = np.empty((len(frequency_bands), 0))

        rows.append(
            {
                "frame_key": key,
                "band_names": frequency_bands,
                "electrode_indices": analysis_electrodes,
                "band_powers (num bands x num elec)": power_array,
            }
        )

    df = pd.DataFrame(rows)
    return df

def fetch_fooof(keys):
    frequency_bands = {
        band_dict['band_name']: (band_dict['lower_freq'], band_dict['upper_freq'])
        for band_dict in analysis.SpectralBand.fetch(as_dict=True, order_by="lower_freq")
    }

    rows = []
    for key in keys:
        src = analysis.FOOOFAnalysis & key & "fooof_param_idx >= 100"
        fooof_param_indices, summary_params = src.fetch("fooof_param_idx", "summary_params")

        analysis_electrodes = key["analysis_elec"]

        aperiodic_offsets = []
        aperiodic_exponents = []
        num_peaks = []
        average_peak_amplitudes = []
        average_peak_widths = []
        r_squared_values = []
        for elec in analysis_electrodes:

            elec_param_idx = 100 + elec
            elec_bool = fooof_param_indices == elec_param_idx

            if np.sum(elec_bool) != 1:
                raise ValueError(f"Expected exactly one match for elec_param_idx {elec_param_idx}, found {np.sum(elec_bool)}")
            
            elec_params = summary_params[elec_bool][0]

            # aperiodic parameters
            aperiodic_offset, aperiodic_exponent = elec_params["aperiodic_params"]
            aperiodic_offsets.append(aperiodic_offset)
            aperiodic_exponents.append(aperiodic_exponent)

            # periodic params
            peaks_dict = {}
            periodic_params = elec_params["periodic_params"]
            if periodic_params.size == 0:

                for band_name, (lower_freq, upper_freq) in frequency_bands.items():
                    peaks_dict[band_name] = {
                        "num_peaks": 0,
                        "average_amplitude": np.nan,
                        "average_width": np.nan
                    }

            else:
                elec_peak_centers, elec_peak_amplitudes, elec_peak_widths = periodic_params.T

                for band_name, (lower_freq, upper_freq) in frequency_bands.items():
                    band_bool = (lower_freq <= elec_peak_centers) & (elec_peak_centers <= upper_freq)
            
                    peaks_dict[band_name] = {
                        "num_peaks": np.sum(band_bool),
                        "average_amplitude": np.mean(elec_peak_amplitudes[band_bool]) if np.sum(band_bool) > 0 else np.nan,
                        "average_width": np.mean(elec_peak_widths[band_bool]) if np.sum(band_bool) > 0 else np.nan
                    }
            num_peaks.append([peak_values["num_peaks"] for peak_values in peaks_dict.values()])
            average_peak_amplitudes.append([peak_values["average_amplitude"] for peak_values in peaks_dict.values()])
            average_peak_widths.append([peak_values["average_width"] for peak_values in peaks_dict.values()])
            
            # quality metrics
            r_squared = elec_params["quality_metrics"][1]
            r_squared_values.append(r_squared)
        
        rows.append({
            "key": key,
            "band_names": np.array([band_name for band_name in frequency_bands.keys()]),
            "electrode_indices": np.array(analysis_electrodes),
            "aperiodic_offsets (num elec)": np.array(aperiodic_offsets),
            "aperiodic_exponents (num elec)": np.array(aperiodic_exponents),
            "num_peaks (num bands x num elec)": np.array(num_peaks),
            "average_peak_amplitudes (num bands x num elec)": np.array(average_peak_amplitudes),
            "average_peak_widths (num bands x num elec)": np.array(average_peak_widths),
            "r_squared_values (num elec)": np.array(r_squared_values)
        })

    df = pd.DataFrame(rows)
    return df

def fetch_coherence(keys):
    
    rows = []
    for key in keys:

        analysis_electrodes = key["analysis_elec"]
        band_names, lower_freqs, upper_freqs = analysis.SpectralBand.fetch("band_name", "lower_freq", "upper_freq", order_by="lower_freq")

        # connectivity
        el_A_indices, el_B_indices, connectivity_values, frequency = (analysis.Coherence.Connectivity & key).fetch(
            "electrode_a", "electrode_b", "coherence", "f")
        connectivity_values = np.stack(connectivity_values)
        frequency = frequency[0] # same for all rows since it's determined by the analysis parameters, so we can just take the first one
        
        connectivity_array = np.full((len(analysis_electrodes), len(analysis_electrodes), len(band_names)), np.nan) # initialize array to hold coherence values for all electrode pairs
        for f, (lower_freq, upper_freq) in enumerate(zip(lower_freqs, upper_freqs)):
            band_mask = (frequency >= lower_freq) & (frequency < upper_freq)

            for a, electrode_A in enumerate(analysis_electrodes): # in data, electrode A is always less than electrode B, so we can iterate through pairs without worrying about duplicates
                for b, electrode_B in enumerate(analysis_electrodes):
                    if electrode_A >= electrode_B:
                        continue

                    pair_mask = (el_A_indices == electrode_A) & (el_B_indices == electrode_B)
                    mean_connectivity = np.mean(connectivity_values[pair_mask, band_mask]) # average connectivity across frequencies within this band

                    connectivity_array[a, b, f] = mean_connectivity

        # synchrony
        if len(analysis_electrodes) == 0:
            raise ValueError("No analysis electrodes available for this key.")
        elif len(analysis_electrodes) == 1:
            amplitude_bands, synchrony_values = (analysis.Coherence.Synchrony & key & f"electrode = '{analysis_electrodes[0]}'"
                                                ).fetch("band_name", "synchrony", order_by="electrode")
            synchrony_values = np.stack(synchrony_values)
        else:
            amplitude_bands, synchrony_values = (analysis.Coherence.Synchrony & key & f"electrode IN {tuple(analysis_electrodes)}"
                                                ).fetch("band_name", "synchrony", order_by="electrode")
            synchrony_values = np.stack(synchrony_values)

        
        synchrony_array = np.full((len(analysis_electrodes), len(band_names), len(band_names)), np.nan) # initialize array to hold synchrony values for all electrodes
        for pha, (lower_freq, upper_freq) in enumerate(zip(lower_freqs, upper_freqs)):
            for amp, amp_name in enumerate(band_names):
                
                # only consider frequency band pairs where the phase band is lower than the amplitude band
                if pha >= amp:
                    continue
                
                phase_mask = (frequency >= lower_freq) & (frequency < upper_freq)
                amplitude_mask = amplitude_bands == amp_name

                synchrony_array[:, pha, amp] = np.mean(synchrony_values[amplitude_mask, :][:, phase_mask], axis=1) # average across freqs within this band
        
        rows.append(
            {
                "frame_key": key,
                "electrode_indices": np.array(analysis_electrodes),
                "band_names": band_names,
                "connectivity_array (num elec x num elec x num bands)": connectivity_array,
                "synchrony_array (num elec x pha bands x amp bands)": synchrony_array
            }
        )

    df = pd.DataFrame(rows)
    return df

def fetch_pac(keys, tensorpac_param_idx=1, band_param_idx=4):

    rows = []
    for key in keys:

        pac_key = (analysis.PhaseAmplitudeCoupling & key & f"tensorpac_param_idx={tensorpac_param_idx}" & f"band_param_idx={band_param_idx}").fetch("KEY")[0]
        pha_vec, amp_vec = (analysis.PhaseAmplitudeCoupling & pac_key).fetch1("pha_vec", "amp_vec")

        analysis_electrodes = key["analysis_elec"]
        pac_array = []
        preferred_phases = []
        for elec in analysis_electrodes:

            pac_key = {
                **pac_key,
                "electrode": elec
            }

            elec_pac_array, elec_preferred_phase = (
                (analysis.PhaseAmplitudeCoupling * analysis.PhaseAmplitudeCoupling.PreferredPhase & pac_key).fetch1(
                    "pac_array", "preferred_phase"
                )
            )

            pac_array.append(elec_pac_array)
            preferred_phases.append(elec_preferred_phase)

        if len(analysis_electrodes) > 0:
            pac_array = np.concatenate(pac_array, axis=2)
            preferred_phases = np.concatenate(preferred_phases, axis=2)
        else:
            pac_array = np.array([])
            preferred_phases = np.array([])

        rows.append(
            {
                "frame_key": key,
                "electrode_indices": np.array(analysis_electrodes),
                "pha_vec": pha_vec,
                "amp_vec": amp_vec,
                "pac_array (num elec x num amp x num phase)": pac_array,
                "preferred phase (num elec x num amp x num phase)": preferred_phases
            }
        )
        
    df = pd.DataFrame(rows)
    return df

# Modeling functions
def fit_mixed_effects_model(df, outcome, fixed_effects, random_effects, references={}, formula=None):
    log_outcomes = ["delta_power", "theta_power", "alpha_power", "beta_power", 
                "gamma_power", "highgamma1_power", "highgamma2_power",
                "burst_height", "firing_rate", "theta_gamma_mean_pac"]    
    analysis_df = df.copy()

    required = [outcome] + fixed_effects + random_effects + ["organoid_id"]

    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    analysis_df = analysis_df.loc[:, required].copy()

    # Give the columns clear names used by the formula.
    analysis_df = analysis_df.rename(columns={
        outcome: "value",
    })    

    # Keep only complete, finite outcome observations.
    analysis_df["value"] = pd.to_numeric(analysis_df["value"], errors="coerce")
    analysis_df = analysis_df.dropna(
        subset=["value"] + fixed_effects + random_effects + ["organoid_id"]
    )
    analysis_df = analysis_df.loc[np.isfinite(analysis_df["value"])].copy()

    if outcome in log_outcomes:
        analysis_df["value"] = pd.to_numeric(analysis_df["value"], errors="coerce")
        analysis_df = analysis_df.loc[analysis_df["value"] > 0].copy()
        analysis_df["value"] = np.log10(analysis_df["value"])

    # create formula
    if formula is None:
        formula = 'value ~ '
        for fixed in fixed_effects:
            if fixed in references:
                formula += f'C({fixed}, Treatment(reference="{references[fixed]}")) + '
            else:
                formula += f'C({fixed}) + '
        formula = formula.rstrip(" + ")

    # create vc formula for random effects
    vc_formula = {
        random: f"0 + C({random})"
        for random in random_effects
        }

    model = smf.mixedlm(
        formula,
        data=analysis_df,
        groups=analysis_df["organoid_id"],
        re_formula="1",
        vc_formula=vc_formula,
    )

    fit_result = model.fit(
        reml=True,
        method="lbfgs",
        maxiter=1000,
    )

    return fit_result, analysis_df, formula

# ── 1. Extract fixed effects for a forest/effect-size plot ────────────────────
def extract_fixed_effects(fit_result, alpha=0.05, drop_intercept=True):
    """
    Return fixed-effect estimates, standard errors, p-values, and Wald CIs.

    Parameters
    ----------
    fit_result : statsmodels MixedLMResults
        Output from model.fit().
    alpha : float
        Type-I error rate used for confidence intervals.
    drop_intercept : bool
        If True, excludes the intercept from the returned table.

    Returns
    -------
    pd.DataFrame
        term, estimate, se, pvalue, ci_lower, ci_upper, significant
    """
    z = norm.ppf(1 - alpha / 2)

    fe = pd.Series(fit_result.fe_params, dtype=float)
    se = pd.Series(fit_result.bse_fe, index=fe.index, dtype=float)
    pvals = pd.Series(fit_result.pvalues, index=fit_result.params.index).reindex(fe.index)

    effects = pd.DataFrame({
        "term": fe.index,
        "estimate": fe.values,
        "se": se.values,
        "pvalue": pvals.values,
    })

    effects["ci_lower"] = effects["estimate"] - z * effects["se"]
    effects["ci_upper"] = effects["estimate"] + z * effects["se"]
    effects["significant"] = effects["pvalue"] < alpha

    if drop_intercept:
        effects = effects.loc[effects["term"] != "Intercept"].copy()

    return effects.reset_index(drop=True)

# ── 2. Plot every fixed effect ────────────────────────────────────────────────
def plot_fixed_effect_sizes(fixed_effects, title="Fixed-effect estimates",
                            xlabel="Estimated effect", alpha=0.05):
    """
    Forest plot for every fixed-effect coefficient in extract_fixed_effects().
    Red points indicate p < alpha; grey points indicate p >= alpha.
    """
    effects = fixed_effects.copy().sort_values("estimate").reset_index(drop=True)

    # only consider terms for incle comparisons 
    single_comparison_terms = [term for term in effects["term"]]
    effects = effects[effects["term"].isin(single_comparison_terms)].reset_index(drop=True)

    colors = np.where(effects["pvalue"] < alpha, "#C62828", "#666666")
    y = np.arange(len(effects))

    fig_height = max(3.0, 0.55 * len(effects) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    ax.hlines(
        y=y,
        xmin=effects["ci_lower"],
        xmax=effects["ci_upper"],
        color=colors,
        linewidth=2.2,
        zorder=2,
    )
    ax.scatter(
        effects["estimate"],
        y,
        color=colors,
        s=65,
        zorder=3,
    )

    for i, row in effects.iterrows():
        p_text = "p < 0.001" if row["pvalue"] < 0.001 else f"p = {row['pvalue']:.3f}"
        ax.annotate(
            p_text,
            xy=(row["ci_upper"], i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=colors[i],
        )
    

    ax.axvline(0, color="black", linestyle="--", linewidth=1, alpha=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(effects["term"], fontsize=7)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    ax.spines[["top", "right", "left"]].set_visible(False)

    plt.tight_layout()
    plt.show()

    return fig, ax

def extract_variance_decomposition(
    fit_result,
    data,
    formula,
    group_name="Organoid",
):
    """
    Decompose model variation into sequential fixed-effect terms, random-effect
    components, and residual variation.

    Fixed-effect shares are sequential (Type-I): their values depend on the
    order of terms in `formula`.
    """
    rhs = formula.split("~", 1)[1].strip()

    # Keep Patsy's metadata BEFORE any pandas operation such as reindex.
    raw_x = dmatrix(rhs, data, return_type="dataframe")
    design_info = raw_x.design_info
    term_slices = design_info.term_name_slices

    # Match the fitted-model coefficient order.
    full_x = raw_x.reindex(
        columns=fit_result.fe_params.index,
        fill_value=0.0,
    )

    beta = fit_result.fe_params.reindex(full_x.columns).to_numpy(dtype=float)

    rows = []
    included_columns = []

    # `term_slices` refers to raw_x columns, which retain Patsy's term map.
    for term_name, term_slice in term_slices.items():

        # The intercept has zero variance, so exclude it.
        if term_name == "Intercept":
            continue

        term_columns = list(raw_x.columns[term_slice])

        # Only retain columns that survived in the fitted model.
        term_columns = [
            column for column in term_columns
            if column in full_x.columns
        ]

        included_columns.extend(term_columns)

        # Intercept plus all fixed-effect terms added so far.
        partial_columns = ["Intercept"] + included_columns
        x_partial = full_x.loc[:, partial_columns]

        beta_partial = fit_result.fe_params.reindex(
            partial_columns
        ).to_numpy(dtype=float)

        partial_prediction = x_partial.to_numpy() @ beta_partial
        partial_var = float(np.var(partial_prediction, ddof=1))

        previous_var = sum(
            row["variance"]
            for row in rows
            if row["component_type"] == "fixed"
        )

        rows.append({
            "component": term_name,
            "component_type": "fixed",
            "variance": max(partial_var - previous_var, 0.0),
        })

    # Top-level organoid random-intercept variance from groups="organoid_id".
    if fit_result.cov_re is not None and fit_result.cov_re.size > 0:
        organoid_var = float(np.diag(fit_result.cov_re).sum())
    else:
        organoid_var = 0.0

    rows.append({
        "component": group_name,
        "component_type": "random",
        "variance": max(organoid_var, 0.0),
    })

    # Variance components supplied through vc_formula, e.g. electrode, window.
    vc_names = getattr(fit_result.model.exog_vc, "names", [])
    vc_values = np.asarray(getattr(fit_result, "vcomp", []), dtype=float)

    for name, variance in zip(vc_names, vc_values):
        rows.append({
            "component": str(name),
            "component_type": "random",
            "variance": max(float(variance), 0.0),
        })

    # Residual observation-level variance.
    rows.append({
        "component": "Residual",
        "component_type": "residual",
        "variance": max(float(fit_result.scale), 0.0),
    })

    variance_df = pd.DataFrame(rows)

    total_variance = variance_df["variance"].sum()
    variance_df["percent_total"] = np.where(
        total_variance > 0,
        100 * variance_df["variance"] / total_variance,
        np.nan,
    )

    return variance_df

# ── 4. Plot variance decomposition ───────────────────────────────────────────
def plot_variance_decomposition(variance_df, title="Variance decomposition"):
    """
    Plot percent total variance for fixed effects, random effects, and residual.
    """
    plot_df = variance_df.sort_values("percent_total", ascending=True).copy()

    palette = {
        "fixed": "#377EB8",
        "random": "#984EA3",
        "residual": "#9E9E9E",
    }
    colors = plot_df["component_type"].map(palette)

    fig_height = max(3.0, 0.55 * len(plot_df) + 1.25)
    fig, ax = plt.subplots(figsize=(9, fig_height))

    ax.barh(
        plot_df["component"],
        plot_df["percent_total"],
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )

    for i, value in enumerate(plot_df["percent_total"]):
        ax.text(
            value + 0.7,
            i,
            f"{value:.1f}%",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max(100, plot_df["percent_total"].max() * 1.22))
    ax.set_xlabel("Percent of model variance")
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.35)
    ax.spines[["top", "right", "left"]].set_visible(False)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=color, label=label.title())
        for label, color in palette.items()
        if label in plot_df["component_type"].values
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="lower right")

    plt.tight_layout()
    plt.show()

    return fig, ax

def plot_organoid_boxes_by_batch(
    data,
    outcome="value",
    batch_col="batch",
    organoid_col="organoid_id",
    color_group=None,
    ylabel=None,
    title=None,
    ylim=None,
    palette="Set2",
    batch_width=1.0,
    box_width=0.65,
    show_points=True,
):
    """
    Plot one box per organoid in ONE figure.

    Every raw observation within an organoid is included in that organoid's
    box; therefore electrode and frame/window observations are pooled together.

    Organoids are sorted by batch. Organoids within a batch are adjacent;
    an additional x-axis gap of `batch_width` is inserted between batches.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format dataframe. Requires only outcome, batch, and organoid.
        Repeated electrode/window rows are retained as raw boxplot values.
    outcome : str, default="value"
        Numeric outcome column.
    batch_col : str, default="batch"
        Batch column used for ordering and inter-batch spacing.
    organoid_col : str, default="organoid_id"
        Organoid identifier column; one box is drawn per organoid.
    color_group : str or None, default=None
        Optional data column that determines box color. If None, color is
        determined by batch.
    ylabel : str or None, default=None
        Y-axis label; defaults to outcome.
    title : str or None, default=None
        Figure title.
    ylim : tuple[float, float] or None, default=None
        Optional y-axis limits, e.g. (0, 2.0).
    palette : str, list, or dict, default="Set2"
        Seaborn palette name, color list, or dict mapping color_group values
        to colors.
    batch_width : float, default=1.0
        Additional blank space inserted between consecutive batches.
        Set to 0 for no extra gap.
    box_width : float, default=0.65
        Width of each organoid box.
    show_points : bool, default=True
        Overlay jittered raw observations from all electrodes/windows.

    Returns
    -------
    fig, ax, summary_df
    """
    required = [outcome, batch_col, organoid_col]

    if color_group is not None:
        required.append(color_group)

    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    # Avoid duplicate columns if color_group equals batch_col.
    required = list(dict.fromkeys(required))
    plot_df = data.loc[:, required].copy()

    if color_group is None:
        color_group = batch_col

    if color_group not in plot_df.columns:
        plot_df[color_group] = data.loc[plot_df.index, color_group]

    plot_df[outcome] = pd.to_numeric(plot_df[outcome], errors="coerce")
    plot_df = plot_df.dropna(subset=[outcome, batch_col, organoid_col])

    # Convert categorical columns to normal strings before adding "Missing".
    for col in [batch_col, organoid_col, color_group]:
        plot_df[col] = (
            plot_df[col]
            .astype("object")
            .fillna("Missing")
            .astype(str)
        )

    # Each organoid should have a single batch and a single color assignment.
    batch_counts = plot_df.groupby(organoid_col, observed=True)[batch_col].nunique()
    bad_batches = batch_counts[batch_counts > 1].index.tolist()
    if bad_batches:
        raise ValueError(
            "Each organoid must have exactly one batch. "
            f"Conflicting assignments: {bad_batches}"
        )

    color_counts = plot_df.groupby(organoid_col, observed=True)[color_group].nunique()
    bad_colors = color_counts[color_counts > 1].index.tolist()
    if bad_colors:
        raise ValueError(
            f"Each organoid must have one '{color_group}' assignment. "
            f"Conflicting assignments: {bad_colors}"
        )

    # Use unique group columns so batch is not duplicated when color_group=batch.
    group_cols = list(dict.fromkeys([batch_col, organoid_col, color_group]))

    summary_df = (
        plot_df
        .groupby(group_cols, observed=True)[outcome]
        .agg(n="count", mean="mean", median="median", std="std")
        .reset_index()
        .sort_values([batch_col, organoid_col], kind="stable")
        .reset_index(drop=True)
    )

    # Sort batches and establish box colors.
    batch_levels = sorted(summary_df[batch_col].unique())
    color_levels = sorted(summary_df[color_group].unique())

    if isinstance(palette, dict):
        color_map = palette.copy()
        missing_colors = set(color_levels) - set(color_map)
        if missing_colors:
            raise ValueError(
                f"Palette is missing values for: {sorted(missing_colors)}"
            )
    else:
        colors = sns.color_palette(palette, n_colors=len(color_levels))
        color_map = dict(zip(color_levels, colors))

    # Assign adjacent box positions within each batch; add space after batches.
    positions = []
    current_x = 0.0
    previous_batch = None

    for _, row in summary_df.iterrows():
        if previous_batch is not None and row[batch_col] != previous_batch:
            current_x += batch_width

        positions.append(current_x)
        current_x += 1.0
        previous_batch = row[batch_col]

    summary_df["x_position"] = positions
    summary_df["box_color"] = summary_df[color_group].map(color_map)

    # Get raw values: all electrode/window values pooled for each organoid.
    box_values = [
        plot_df.loc[
            plot_df[organoid_col] == organoid,
            outcome,
        ].to_numpy(dtype=float)
        for organoid in summary_df[organoid_col]
    ]

    fig_width = max(8, 0.80 * len(summary_df) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_width, 6.5))

    bp = ax.boxplot(
        box_values,
        positions=summary_df["x_position"].to_numpy(),
        widths=box_width,
        patch_artist=True,
        showfliers=True,
        medianprops={"color": "black", "linewidth": 1.8},
        whiskerprops={"color": "black", "linewidth": 1.1},
        capprops={"color": "black", "linewidth": 1.1},
        boxprops={"edgecolor": "black", "linewidth": 1.1},
        flierprops={
            "marker": "o",
            "markersize": 3,
            "markeredgecolor": "black",
            "alpha": 0.40,
        },
    )

    # Assign the desired color to each organoid box.
    for box, color in zip(bp["boxes"], summary_df["box_color"]):
        box.set_facecolor(color)
        box.set_alpha(0.78)

    # Overlay all raw electrode/window values for every organoid.
    if show_points:
        rng = np.random.default_rng(42)

        for x_pos, values, color in zip(
            summary_df["x_position"],
            box_values,
            summary_df["box_color"],
        ):
            jitter = rng.normal(loc=x_pos, scale=0.07, size=len(values))

            ax.scatter(
                jitter,
                values,
                s=12,
                color=color,
                alpha=0.32,
                edgecolor="white",
                linewidth=0.25,
                zorder=3,
            )

    # Add a light separator/gap label for each batch.
    for batch in batch_levels:
        batch_rows = summary_df.loc[summary_df[batch_col] == batch]
        left = batch_rows["x_position"].min() - 0.5
        right = batch_rows["x_position"].max() + 0.5

        ax.axvspan(left, right, color="black", alpha=0.025, zorder=0)

        ax.text(
            (left + right) / 2,
            1.01,
            str(batch),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    ax.set_xticks(summary_df["x_position"])
    ax.set_xticklabels(
        summary_df[organoid_col],
        rotation=45,
        ha="right",
        fontweight="bold",
    )

    ax.set_xlabel("Organoid ID")
    ax.set_ylabel(ylabel or outcome, fontweight="bold")
    ax.set_title(title or f"{outcome} by organoid and batch", fontweight="bold", pad=50)

    if ylim is not None:
        ax.set_ylim(ylim)

    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)

    legend_handles = [
        Patch(
            facecolor=color_map[level],
            edgecolor="black",
            label=f"{level}",
        )
        for level in color_levels
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=min(len(legend_handles), 5),
        frameon=False,
    )

    fig.tight_layout()

    return fig, ax, summary_df