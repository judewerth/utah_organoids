# Figure planning guide

A map of the analyses, saved figures and findings available for planning paper figures. Findings are copied from the notebooks. Re-check them if the data or models change.

## Dataset

24 organoids. *Healthy* and *gbm* are the two conditions. Metrics come from 5-minute frames in the first and last 2 days of each Control recording ("start" and "end").

| batch | lineage | condition | organoids | missing end recording |
|---|---|---|---|---|
| batch0 | H9 | healthy | O09–O12 | |
| batch1 | H9 | healthy | O13–O16 | |
| batch2 | H9 | gbm | O17–O20 | O19, O20 |
| batch3 | IF3 | healthy | O21–O24 | O21 |
| batch4 | F2M9 | gbm | O25–O28 | |
| batch5 | F2M9 | healthy | O29–O32 | O30 |

Availability is for all electrodes inside the organoid. With active electrodes only (firing rate ≥ 0.03 Hz), 19 organoids remain, and only two gbm organoids (O26, O27) have both timepoints.

The metrics CSVs are unpublished and not in this repo. `notebooks/CREATE_functional_metrics.ipynb` builds them from the database.

## Figure 3: example session (O09_frame0)

Source: `notebooks/CREATE_Figure3.ipynb`. Files are in `figures/figure3/` as PNG and PDF, with the prefix `O09_frame0_`.

| Panel | File | Main settings |
|---|---|---|
| Population firing rate with bursts | `population_rate` | `BURST_PARAM_IDX = 1` |
| Burst statistics | `burst_stats` | same bursts |
| LFP spectrogram, most active electrode | `spectrogram_e24` | `SPEC_PARAM_IDX = 0` |
| Phase-amplitude coupling | `pac_e24` | `PAC_PARAM_IDX = 1`, `PAC_BAND_IDX = 4` |
| Unit quality metrics before curation | `unit_metrics_ps409` | Kilosort4 paramset 409 |
| Sorted-unit raster | `sorted_raster_ps409` | 8 units, 5 kept (2 SUA, 3 MUA) |
| Unit waveforms | `unit_waveforms_ps409` | |
| STTC histogram | `sttc_hist_ps409` | Δt = 20 ms, 200 jitter shuffles |
| STTC network map | `sttc_map_ps409` | 4 of 10 pairs with p < 0.05 |
| Spike latency, units 2 and 3 | `latency_ps409_id2-id3` | |

Spectral fits for the same session are in `notebooks/FIT_fooof_model.ipynb`. They aren't exported to `figures/`.

## Candidate example sessions

Source: `notebooks/CREATE_multimodal_examples.ipynb` (27 MB). Reduced-size copies of its plots are in `figures/multimodal/`, named `{organoid}_{frame}_{type}.png`.

- **Types:** `population_rate`, `spectrogram`, `coherence`, `pac`, and `combined` (population rate, raster and spectrogram)
- **Sessions (21):** O09 (0, 5), O12 (6), O14 (1, 2, 4), O15 (7), O17 (4, 6), O18 (7, 8, 9), O19 (3, 4, 5), O22 (1, 6), O27 (6, 7, 9), O31 (4)
- `O14_active_frames.png` shows how frames were chosen.

## Group statistics

Source: `notebooks/ANALYZE_mixed_effect_groups.ipynb`. It has one mixed-effects model per metric, volcano plots, variance decomposition and organoid-level trajectories.

**End vs start, healthy organoids**
- Spiking is about 3× lower and more regular.
- LFP power is 1.5–3× lower in every band, with no change in spectral slope.
- Population bursts are smaller and shorter but just as frequent.
- Interelectrode coherence falls by about 20–25%.

**gbm vs healthy**
- No metric differs significantly at the start.
- gbm organoids don't show the healthy decline in spiking and LFP power. Their burst rate and duration rise, with fewer electrodes active.
- Burst duration is the most robust gbm-specific effect. It is driven mostly by O18, with O27 keeping its long bursts.

## Spectral fits (O09_frame0)

- The 1–50 Hz power law has an exponent of about 2.5, for the most active electrode and for the electrode mean.
- Above about 65 Hz the spectrum is nearly flat, so high-gamma "oscillations" are broadband power, not rhythms.

## Limits to plan around

- **Few gbm organoids with both timepoints:** 2 with active electrodes, 6 with all electrodes.
- **gbm is confounded with batch.** batch2 and batch4 contain only gbm organoids.
- **Burst duration has a floor.** 42% of values sit at the detector's minimum (about 429).
- **Unit electrodes are stored incorrectly in the database** because the channel map is applied twice. `CREATE_Figure3` and `EXPLORE_spike_sorting` correct for this. Check any other use of unit electrodes.
- **O18 spike sorting isn't convincing.** No run shows clear single units (`EXPLORE_spike_sorting.ipynb`).

## Open questions

1. What is the main claim of each figure, and which of these panels support it?
2. Which sessions should be the healthy and gbm examples?
3. Should group figures use active electrodes, all electrodes, or both?
4. Is paramset 409 final for the sorted-unit panels? It keeps 5 units; paramset 406 keeps 10 with its own cutoffs.
5. `LIKELY_DUPLICATES` in `CREATE_Figure3` was set for paramset 406 and matches no pair in 409. Do any 409 units need the same treatment?

## Archived notebooks

`notebooks/archive/` holds earlier versions of the group statistics. `ANALYZE_gbm_effect` also explains why pooled firing rates misleadingly rise from start to end (Simpson's paradox).
