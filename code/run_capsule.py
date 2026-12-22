import warnings

warnings.filterwarnings("ignore")

# GENERAL IMPORTS
import argparse
import json
import logging
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# SPIKEINTERFACE
import spikeinterface as si
import spikeinterface.exporters as sexp
from spikeinterface.core import ChannelSparsity, NumpySorting
from spikeinterface.core.base import minimum_spike_dtype
from aind_data_schema.components.identifiers import Code

# AIND
from aind_data_schema.core.processing import DataProcess, ProcessStage
from aind_data_schema_models.process_names import ProcessName

URL = "https://github.com/AllenNeuralDynamics/aind-ephys-export-phy"
VERSION = "2.0"

data_folder = Path("../data/")
scratch_folder = Path("../scratch")
results_folder = Path("../results/")

# Define argument parser
parser = argparse.ArgumentParser(description="Curate ecephys data")

save_binary_group = parser.add_mutually_exclusive_group()
save_binary_help = "Whether to save the recording to binary"
save_binary_group.add_argument(
    "--save-binary", action="store_true", help=save_binary_help
)
save_binary_group.add_argument("static_save_binary", nargs="?", help=save_binary_help)

# Second positional argument: the App Panel's second parameter
phy_export_group = parser.add_mutually_exclusive_group()
phy_export_help = (
    "Which Phy export to write: 'subsampled' (default; waveforms from the waveform "
    "sampling capsule), 'full' (the analyzer's random_spikes waveforms, as "
    "export_to_phy writes them) or 'both' (phy_<recording>/phy-full and "
    "phy_<recording>/phy-subsampled). Spike times are in clock time in every case, "
    "when the timestamps are connected."
)
phy_export_group.add_argument("static_phy_export", nargs="?", default=None, help=phy_export_help)
phy_export_group.add_argument("--phy-export", default="subsampled", help=phy_export_help)

n_jobs_group = parser.add_mutually_exclusive_group()
n_jobs_help = (
    "Number of jobs to use for parallel processing. Default is -1 (all available cores). "
    "It can also be a float between 0 and 1 to use a fraction of available cores"
)
n_jobs_group.add_argument("static_n_jobs", nargs="?", default="-1", help=n_jobs_help)
n_jobs_group.add_argument("--n-jobs", default="-1", help=n_jobs_help)

parser.add_argument(
    "--params",
    default=None,
    help="Path to the parameters file or JSON string. If given, it will override all other arguments.",
)

# Spike times converted per block, to keep memory bounded for billions of spikes
SPIKE_TIME_BLOCK = 100_000_000
# Valid intervals shorter than this, between gaps/filler, are excluded too: a few
# spikes in a sub-ms interval would show as huge firing rates in Phy
MIN_VALID_INTERVAL_S = 1.0

# Extensions export_to_phy reads (PCs are not exported)
PHY_EXTENSIONS = (
    "random_spikes",
    "waveforms",
    "templates",
    "template_similarity",
    "spike_amplitudes",
    "quality_metrics",
    "template_metrics",
)
# Per-spike extensions stay lazy: amplitudes.npy is written from them in blocks
# (4 B per spike, ~31 GB for 7.7 billion spikes, if read whole)
LAZY_EXTENSIONS = ("spike_amplitudes",)
SPIKE_DTYPE = np.dtype(minimum_spike_dtype)


def load_extension_data_in_memory(analyzer) -> None:
    """Read the data of the extensions export_to_phy uses into numpy arrays.

    A lazily loaded analyzer keeps extension data in zarr arrays, which
    export_to_phy indexes like numpy (e.g. amplitudes[:, np.newaxis]) and fails
    on. The spike vector and the per-spike extensions stay lazy (only accessed
    in blocks, by export_to_phy_streamed). Every extension is loaded here, before
    export_to_phy_streamed swaps in its stand-in sorting.
    """
    for name in PHY_EXTENSIONS:
        extension = analyzer.get_extension(name)
        if extension is None or name in LAZY_EXTENSIONS:
            continue
        for key, value in extension.data.items():
            # zarr (or other array-like) data; DataFrames and numpy arrays stay
            if not isinstance(value, np.ndarray) and hasattr(value, "shape") and hasattr(value, "dtype"):
                extension.data[key] = np.asarray(value)


SUBSET = "_phy_spikes_subset"
# Selected spikes whose frames are checked against the sorting
SUBSET_CHECK_SPIKES = 10_000

# --phy-export values, and the subfolders of phy_<recording> written with "both"
PHY_EXPORT_MODES = {"subsampled": "subsampled", "subsampling": "subsampled", "full": "full", "both": "both"}
BOTH_SUBFOLDERS = {"full": "phy-full", "subsampled": "phy-subsampled"}


def find_sampled_waveforms(recording_name: str, analyzer) -> Path | None:
    """The waveform sampling capsule's folder for this recording, if it matches.

    The sampled spikes are rows of the sorting's spike vector, so they are only
    used when the folder was made from this sorting: same spike and unit counts,
    unit ids, waveform length, and frames of a sample of the selected spikes.
    """
    folder = next(
        (p for p in data_folder.rglob(f"phy_waveforms_{recording_name}") if p.is_dir()), None
    )
    if folder is None:
        return None
    manifest_file = folder / f"{SUBSET}.manifest.json"
    if not manifest_file.is_file():
        logging.warning(f"\t{folder.name} has no manifest: not using it")
        return None
    manifest = json.loads(manifest_file.read_text())
    source = manifest.get("source_sorting", {})
    spike_vector = analyzer.sorting.to_spike_vector()
    templates_ext = analyzer.get_extension("templates")
    reasons = []
    if manifest.get("format") != "phy_spikes_subset" or manifest.get("format_version") != 1:
        reasons.append("unknown format")
    if source.get("num_spikes") != len(spike_vector):
        reasons.append(f"{source.get('num_spikes')} spikes vs {len(spike_vector)} in the sorting")
    if source.get("unit_ids") != [str(u) for u in analyzer.unit_ids]:
        reasons.append("different unit ids")
    extraction = manifest.get("waveform_extraction", {})
    if templates_ext is not None and (
        extraction.get("nbefore_samples") != templates_ext.nbefore
        or extraction.get("nafter_samples") != templates_ext.nafter
    ):
        reasons.append("waveform length differs from the templates")
    if not reasons:
        rows = np.load(folder / f"{SUBSET}.spikes.npy", mmap_mode="r")
        frames = np.load(folder / f"{SUBSET}.sample_index.npy", mmap_mode="r")
        check = np.unique(np.linspace(0, rows.size - 1, min(rows.size, SUBSET_CHECK_SPIKES)).astype(np.int64))
        if rows.size:
            sample_index = spike_vector["sample_index"]
            check_rows = np.asarray(rows[check])
            # zarr (lazy analyzer) or numpy
            sorting_frames = (
                sample_index.oindex[check_rows] if hasattr(sample_index, "oindex")
                else np.asarray(sample_index)[check_rows]
            )
            if not np.array_equal(sorting_frames, np.asarray(frames[check])):
                reasons.append("selected spikes' frames differ from the sorting")
    if reasons:
        logging.warning(f"\tNot using {folder.name}: {'; '.join(reasons)}")
        return None
    return folder


def _take_rows(array, rows: np.ndarray) -> np.ndarray:
    """array[rows] for a zarr array (orthogonal selection, reads only those chunks) or numpy."""
    if hasattr(array, "oindex"):
        return np.asarray(array.oindex[rows])
    return np.asarray(array[rows])


def _write_random_spikes_subset(analyzer, output_folder: Path, unit_index, unit_ids) -> None:
    """The _phy_spikes_subset files of export_to_phy(add_waveforms=True), from the
    random_spikes rows only.

    export_to_phy gets the selected spikes' units with get_random_spikes(), which
    indexes the spike vector with an array: a lazy one is read whole for that.
    Same files and layout otherwise: spikes, channels (-1 padded) and waveforms,
    in spike-vector order, for the non-empty units `unit_ids`.
    """
    random_spikes_ext = analyzer.get_extension("random_spikes")
    waveforms_ext = analyzer.get_extension("waveforms")
    if random_spikes_ext is None or waveforms_ext is None:
        logging.warning(
            "\tCannot save the phy spikes-waveforms subset: the 'waveforms' or "
            "'random_spikes' extension is not computed."
        )
        return
    sorting = analyzer.sorting
    sparsity = analyzer.sparsity if analyzer.is_sparse() else ChannelSparsity.create_dense(analyzer)
    sparse_dict = sparsity.unit_id_to_channel_indices

    subset_spike_indices = np.asarray(random_spikes_ext.get_data()).astype(np.int64)
    subset_waveforms = np.asarray(waveforms_ext.get_data())
    # order by absolute spike index, matching the row order of spike_times.npy
    order = np.argsort(subset_spike_indices, kind="stable")
    subset_spike_indices = subset_spike_indices[order]
    subset_waveforms = subset_waveforms[order]
    subset_unit_index = _take_rows(unit_index, subset_spike_indices)

    max_num_channels_wf = max(len(chan_inds) for chan_inds in sparse_dict.values())
    num_subset_spikes, num_samples_wf = subset_waveforms.shape[:2]
    # phy expects -1 for "no channel" padding
    spike_channels = -np.ones((num_subset_spikes, max_num_channels_wf), dtype="int32")
    spike_waveforms = np.zeros(
        (num_subset_spikes, num_samples_wf, max_num_channels_wf), dtype=subset_waveforms.dtype
    )
    # A sparse waveforms extension already stores only (and in order) the
    # analyzer's sparse channels; a dense one needs them selected
    waveforms_ext_is_sparse = waveforms_ext.sparsity is not None
    for unit_id in unit_ids:
        spike_mask = subset_unit_index == sorting.id_to_index(unit_id)
        if not np.any(spike_mask):
            continue
        chan_inds = sparse_dict[unit_id]
        spike_channels[spike_mask, : len(chan_inds)] = chan_inds
        unit_waveforms = subset_waveforms[spike_mask]
        spike_waveforms[spike_mask, :, : len(chan_inds)] = (
            unit_waveforms[:, :, : len(chan_inds)]
            if waveforms_ext_is_sparse
            else unit_waveforms[:, :, chan_inds]
        )
    np.save(output_folder / f"{SUBSET}.spikes.npy", subset_spike_indices)
    np.save(output_folder / f"{SUBSET}.channels.npy", spike_channels)
    np.save(output_folder / f"{SUBSET}.waveforms.npy", spike_waveforms)


def export_to_phy_streamed(analyzer, output_folder: Path, add_waveforms: bool, **export_kwargs) -> None:
    """export_to_phy, with the per-spike files written one block at a time.

    For billions of spikes, export_to_phy runs out of memory: it materializes the
    whole spike vector (to_spike_vector(concatenated=False) slices a lazy one into
    memory, 24 B per spike), calls get_unit_spike_train for every unit (which
    caches a reordered copy of the spike vector) and reads all the amplitudes:
    ~250 GB for 7.7 billion spikes.

    Instead, export_to_phy runs on a stand-in sorting with the same units and one
    spike per non-empty unit. It writes every per-unit file as before (params.py,
    templates, similarity, channel maps, metrics and cluster tsvs, the binary).
    spike_times, spike_templates, spike_clusters and amplitudes are then replaced
    by the full ones, read from the lazy spike vector and amplitudes in blocks,
    with the same dtypes and values as export_to_phy writes, and the random_spikes
    waveform subset (add_waveforms) is written from the selected rows only.
    """
    sorting = analyzer.sorting
    assert sorting.get_num_segments() == 1, "Export to phy only works with one segment"
    spikes = sorting.to_spike_vector()  # lazy for a lazily loaded zarr analyzer
    num_spikes = len(spikes)
    sample_index, unit_index = spikes["sample_index"], spikes["unit_index"]
    unit_ids = sorting.unit_ids

    # Spikes per unit: export_to_phy leaves out the empty units
    counts = np.zeros(len(unit_ids), dtype=np.int64)
    for i0 in range(0, num_spikes, SPIKE_TIME_BLOCK):
        counts += np.bincount(
            np.asarray(unit_index[i0 : i0 + SPIKE_TIME_BLOCK]), minlength=len(unit_ids)
        )

    amplitudes_ext = analyzer.get_extension("spike_amplitudes")
    if amplitudes_ext is None:
        # As export_to_phy does (needs the recording)
        analyzer.compute("spike_amplitudes")
        amplitudes_ext = analyzer.get_extension("spike_amplitudes")
    amplitudes = amplitudes_ext.data["amplitudes"]
    if len(amplitudes) != num_spikes:
        raise RuntimeError(f"{len(amplitudes):,} spike amplitudes for {num_spikes:,} spikes")

    stand_in_spikes = np.zeros(np.count_nonzero(counts), dtype=SPIKE_DTYPE)
    stand_in_spikes["unit_index"] = np.flatnonzero(counts)
    stand_in = NumpySorting(stand_in_spikes, sorting.sampling_frequency, unit_ids)
    # Unit properties (group, curation labels) go into the cluster tsvs
    for key in sorting.get_property_keys():
        stand_in.set_property(key, sorting.get_property(key))
    analyzer.sorting = stand_in
    try:
        sexp.export_to_phy(
            analyzer,
            output_folder=output_folder,
            compute_pc_features=False,
            compute_amplitudes=False,
            add_waveforms=False,
            **export_kwargs,
        )
    finally:
        analyzer.sorting = sorting

    # Per-spike files, as export_to_phy writes them: (num_spikes, 1), spike-vector order
    sources = {
        "spike_times.npy": (sample_index, SPIKE_DTYPE["sample_index"]),
        "spike_templates.npy": (unit_index, SPIKE_DTYPE["unit_index"]),
        "spike_clusters.npy": (unit_index, SPIKE_DTYPE["unit_index"]),
        "amplitudes.npy": (amplitudes, np.dtype(amplitudes.dtype)),
    }
    targets = {
        name: np.lib.format.open_memmap(
            output_folder / name, mode="w+", dtype=dtype, shape=(num_spikes, 1)
        )
        for name, (_, dtype) in sources.items()
    }
    for i0 in range(0, num_spikes, SPIKE_TIME_BLOCK):
        i1 = min(i0 + SPIKE_TIME_BLOCK, num_spikes)
        units = np.asarray(unit_index[i0:i1])
        targets["spike_times.npy"][i0:i1, 0] = np.asarray(sample_index[i0:i1])
        targets["spike_templates.npy"][i0:i1, 0] = units
        targets["spike_clusters.npy"][i0:i1, 0] = units
        targets["amplitudes.npy"][i0:i1, 0] = np.asarray(amplitudes[i0:i1])
        del units
    for target in targets.values():
        target.flush()
    del targets
    logging.info(f"\tWrote the per-spike files ({num_spikes:,} spikes) in blocks")

    if add_waveforms:
        _write_random_spikes_subset(analyzer, output_folder, unit_index, unit_ids[counts > 0])


# Phy files with one row per spike (pc_features only if PCs were exported)
PER_SPIKE_FILES = (
    "spike_times.npy",
    "spike_templates.npy",
    "spike_clusters.npy",
    "amplitudes.npy",
    "pc_features.npy",
)
# Waveform subset files with one row per stored waveform
PER_WAVEFORM_FILES = ("spikes", "channels", "waveforms", "sample_index")


def _remove_rows(path: Path, rows: np.ndarray) -> None:
    """Rewrite a .npy without the given rows (sorted, unique), in blocks."""
    source = np.load(path, mmap_mode="r")
    temporary = path.with_name(f"{path.stem}.tmp.npy")
    target = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=source.dtype,
        shape=(source.shape[0] - rows.size, *source.shape[1:]),
    )
    # Kept runs between removed rows
    edges = np.concatenate([[-1], rows, [source.shape[0]]])
    out = 0
    for run_start, run_end in zip(edges[:-1] + 1, edges[1:]):
        for i0 in range(run_start, run_end, SPIKE_TIME_BLOCK):
            i1 = min(i0 + SPIKE_TIME_BLOCK, run_end)
            target[out : out + i1 - i0] = source[i0:i1]
            out += i1 - i0
    target.flush()
    del target, source
    os.replace(temporary, path)


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted, non-overlapping [start, end) intervals (touching ones joined)."""
    merged = []
    for start, end in sorted(i for i in intervals if i[1] > i[0]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def clock_ticks(timestamps: dict):
    """frames -> elapsed clock ticks, round((clock(frame) - clock_start) * fs), with
    clock() the piecewise-linear mapping of timestamps_<recording_name>.json."""
    fs = timestamps["sampling_frequency"]
    mapping_frames = np.asarray(timestamps["mapping"]["pipeline_frame"], dtype=np.float64)
    mapping_clock = np.asarray(timestamps["mapping"]["clock_s"], dtype=np.float64)
    clock_start = timestamps["clock_start_s"]

    def to_ticks(frames) -> np.ndarray:
        clock = np.interp(np.asarray(frames, dtype=np.float64), mapping_frames, mapping_clock)
        return np.round((clock - clock_start) * fs).astype(np.int64)

    return to_ticks


# Values of spike_noise.npy
SPIKE_NOISE_CODES = {"none": 0, "line_noise": 1, "flatlining": 2}


def find_noise_file(recording_name: str) -> Path | None:
    """The noise collector's noise_<recording_name>.json (regions in pipeline frames)."""
    for path in sorted(data_folder.rglob(f"noise_{recording_name}.json")):
        try:
            if "has_clock" in json.loads(path.read_text()):  # not preprocessing's per-job file
                return path
        except Exception:
            continue
    return None


def noise_intervals(noise: dict) -> dict[str, list[tuple[int, int]]]:
    """{kind: [(start, end) pipeline frames]}: flatlining events (whole extent) and
    line-noise regions."""
    return {
        "flatlining": [
            (int(e["pipeline_start_frame"]), int(e["pipeline_end_frame"]))
            for e in (noise.get("flatlining") or {}).get("events", [])
        ],
        "line_noise": [
            (int(r["pipeline_start_frame"]), int(r["pipeline_end_frame"]))
            for r in (noise.get("line_noise") or {}).get("regions", [])
        ],
    }


def add_noise_to_phy(phy_folder: Path, noise_file: Path, to_ticks) -> str:
    """noise.json, spike_noise.npy and cluster_noise_fraction.tsv in a Phy folder.

    Annotation only: no spike is removed and no other Phy file changes; phytastic
    decides from these files what to do with the spikes in noise.

    noise.json is the noise collector's file plus "phy": the intervals in the units
    of spike_times.npy (clock ticks after the clock-time conversion, else frames).
    spike_noise.npy: per spike (rows of spike_times.npy), 0 none, 1 line noise,
    2 flatlining (flatlining wins where both). cluster_noise_fraction.tsv: each
    cluster's share of spikes in noise (a column in Phy's cluster view).
    """
    noise = json.loads(noise_file.read_text())
    frames = noise_intervals(noise)
    units = "elapsed_ticks" if to_ticks is not None else "frames"
    converted = {
        kind: [
            (int(to_ticks(a)), int(to_ticks(b - 1)) + 1) if to_ticks is not None else (a, b)
            for a, b in intervals
        ]
        for kind, intervals in frames.items()
    }
    spike_times = np.load(phy_folder / "spike_times.npy", mmap_mode="r")[:, 0]
    flags = np.zeros(spike_times.shape[0], dtype=np.uint8)
    for kind in ("line_noise", "flatlining"):
        for a, b in converted[kind]:
            flags[np.searchsorted(spike_times, a) : np.searchsorted(spike_times, b)] = SPIKE_NOISE_CODES[kind]
    del spike_times
    np.save(phy_folder / "spike_noise.npy", flags)

    clusters = np.load(phy_folder / "spike_clusters.npy", mmap_mode="r")
    clusters = np.asarray(clusters).reshape(-1)
    cluster_ids = np.unique(clusters)
    index = np.searchsorted(cluster_ids, clusters)
    total = np.bincount(index, minlength=cluster_ids.size)
    noisy = np.bincount(index, weights=flags > 0, minlength=cluster_ids.size)
    pd.DataFrame(
        {"cluster_id": cluster_ids, "noise_fraction": np.round(noisy / np.maximum(total, 1), 6)}
    ).to_csv(phy_folder / "cluster_noise_fraction.tsv", sep="\t", index=False)

    noise["phy"] = {
        "units": units,
        "spike_noise_codes": SPIKE_NOISE_CODES,
        "flatlining": [list(v) for v in converted["flatlining"]],
        "line_noise": [list(v) for v in converted["line_noise"]],
        "num_spikes": int(flags.size),
        "num_spikes_in_flatlining": int((flags == SPIKE_NOISE_CODES["flatlining"]).sum()),
        "num_spikes_in_line_noise": int((flags == SPIKE_NOISE_CODES["line_noise"]).sum()),
    }
    (phy_folder / "noise.json").write_text(json.dumps(noise, indent=2))
    return (
        f"noise from {noise_file.name}: {len(frames['flatlining'])} flatlining event(s), "
        f"{len(frames['line_noise'])} line-noise region(s); "
        f"{noise['phy']['num_spikes_in_flatlining']:,} + {noise['phy']['num_spikes_in_line_noise']:,} "
        f"spike(s) flagged in spike_noise.npy"
    )


def convert_export_to_clock(
    phy_folder: Path, timestamps: dict, num_frames: int
) -> tuple[str | None, dict]:
    """Put every time of the Phy export in clock time, from the timestamp alignment capsule.

    Frames on the pipeline timeline, where acquisition gaps are absent, become
    ticks of clock time since the first frame: round((clock(frame) - clock_start) * fs),
    with clock() the piecewise-linear mapping of timestamps_<recording_name>.json.
    This applies to spike_times.npy and, when present, to the waveform subset's
    sample_index and window_bounds, with num_samples in clock ticks.

    The gaps (no samples) and filler regions (padding samples, zero traces) are
    left out of valid_intervals, written to params.py and the subset manifest,
    and so are valid intervals shorter than MIN_VALID_INTERVAL_S between them.
    The few spikes that fall inside them are removed from every per-spike file
    and listed in removed_spikes_outside_valid_intervals.csv; stored waveforms
    follow their spikes.

    Returns (why the conversion was skipped or None, summary).
    """
    if not timestamps.get("has_timestamps", False):
        return "the raw recording has no timestamps", {}
    if timestamps["pipeline_num_frames"] != num_frames:
        return (
            f"it covers {timestamps['pipeline_num_frames']:,} frames but the "
            f"recording has {num_frames:,}"
        ), {}
    # Raw data in Phy is indexed by frame: shifted spike times would not line up.
    # Without raw data, params.py has dat_path = None or (absolute paths) r'None'
    params_text = (phy_folder / "params.py").read_text()
    if not re.search(r"""^dat_path\s*=\s*(?:None|r?['"]None['"])\s*$""", params_text, re.M):
        return "the export has raw data (dat_path), which is indexed by frame", {}

    fs = timestamps["sampling_frequency"]
    to_ticks = clock_ticks(timestamps)

    # ── spike_times ─────────────────────────────────────────────────────────
    spike_times = np.load(phy_folder / "spike_times.npy", mmap_mode="r+")
    previous_last = None
    for i0 in range(0, spike_times.shape[0], SPIKE_TIME_BLOCK):
        converted = to_ticks(spike_times[i0 : i0 + SPIKE_TIME_BLOCK, 0]).astype(
            spike_times.dtype
        )
        if np.any(np.diff(converted) < 0) or (
            previous_last is not None and converted[0] < previous_last
        ):
            raise RuntimeError("Converted spike times are not in order")
        spike_times[i0 : i0 + SPIKE_TIME_BLOCK, 0] = converted
        previous_last = converted[-1]
    spike_times.flush()
    del spike_times

    # ── Recording length and valid intervals, in ticks ──────────────────────
    time_base = {"kind": "elapsed_ticks", "ticks_per_second": fs}
    # Ticks [0, num_ticks): up to just after the last frame
    num_ticks = int(to_ticks(num_frames - 1)) + 1
    invalid = []
    for region in timestamps.get("filler_regions", []):
        invalid.append(
            (int(to_ticks(region["pipeline_start"])), int(to_ticks(region["pipeline_end"] - 1)) + 1)
        )
    for gap in timestamps.get("gaps", []):
        # Clock time between the last sample before the gap and the first after it
        frame = gap["pipeline_frame"]
        invalid.append((int(to_ticks(frame - 1)) + 1, int(to_ticks(frame))))
    invalid = _merge_intervals([(max(0, a), min(num_ticks, b)) for a, b in invalid])

    def complement(intervals):
        valid, position = [], 0
        for start, end in intervals:
            if start > position:
                valid.append((position, start))
            position = end
        if position < num_ticks:
            valid.append((position, num_ticks))
        return valid

    valid = complement(invalid)
    # No tiny isolated valid intervals: they join the gap/filler around them
    short_valid = []
    if invalid:
        min_valid_ticks = int(round(MIN_VALID_INTERVAL_S * fs))
        short_valid = [(a, b) for a, b in valid if b - a < min_valid_ticks]
        if short_valid:
            invalid = _merge_intervals(invalid + short_valid)
            valid = complement(invalid)

    # ── Spikes outside the valid intervals ──────────────────────────────────
    spike_times = np.load(phy_folder / "spike_times.npy", mmap_mode="r")[:, 0]
    removed = np.unique(
        np.concatenate(
            [
                np.arange(np.searchsorted(spike_times, a), np.searchsorted(spike_times, b))
                for a, b in invalid
            ]
            + [np.zeros(0, dtype=np.int64)]
        )
    ).astype(np.int64)
    num_spikes = spike_times.shape[0]
    if removed.size:
        clusters = np.load(phy_folder / "spike_clusters.npy", mmap_mode="r")[:, 0]
        pd.DataFrame(
            {
                "spike_row": removed,
                "cluster_id": np.asarray(clusters[removed]),
                "clock_tick": np.asarray(spike_times[removed]),
                "clock_s_from_start": np.asarray(spike_times[removed]) / fs,
            }
        ).to_csv(phy_folder / "removed_spikes_outside_valid_intervals.csv", index=False)
        del clusters
    del spike_times
    for name in PER_SPIKE_FILES:
        if removed.size and (phy_folder / name).is_file():
            _remove_rows(phy_folder / name, removed)

    # ── Waveform subset: rows follow the removal, times become ticks ────────
    subset_spikes_file = phy_folder / f"{SUBSET}.spikes.npy"
    removed_waveforms = 0
    if subset_spikes_file.is_file():
        rows = np.load(subset_spikes_file)
        dropped = np.flatnonzero(np.isin(rows, removed))
        removed_waveforms = int(dropped.size)
        if dropped.size:
            for name in PER_WAVEFORM_FILES:
                path = phy_folder / f"{SUBSET}.{name}.npy"
                if path.is_file():
                    _remove_rows(path, dropped)
            rows = np.load(subset_spikes_file)
        # Same rows in the shortened per-spike files
        np.save(subset_spikes_file, rows - np.searchsorted(removed, rows))

        sample_index_file = phy_folder / f"{SUBSET}.sample_index.npy"
        if sample_index_file.is_file():
            ticks = to_ticks(np.load(sample_index_file))
            np.save(sample_index_file, ticks)
            # The stored waveforms' times must be their spikes' times
            spike_times = np.load(phy_folder / "spike_times.npy", mmap_mode="r")[:, 0]
            rows = np.load(subset_spikes_file)
            check = np.unique(
                np.linspace(0, rows.size - 1, min(rows.size, SUBSET_CHECK_SPIKES)).astype(np.int64)
            )
            if rows.size and not np.array_equal(np.asarray(spike_times[rows[check]]), ticks[check]):
                raise RuntimeError("Stored waveform times differ from their spike times")
            del spike_times
        window_bounds_file = phy_folder / f"{SUBSET}.window_bounds.npy"
        bridging_windows = []
        if window_bounds_file.is_file():
            bounds = np.load(window_bounds_file)
            # [start, end) frames → [start, end) ticks
            tick_bounds = np.stack(
                [to_ticks(bounds[:, 0]), to_ticks(bounds[:, 1] - 1) + 1], axis=1
            )
            np.save(window_bounds_file, tick_bounds)
            # Windows must not span a gap or filler (waveform sampling avoids them)
            bridging_windows = [
                int(w)
                for w, (start, end) in enumerate(tick_bounds)
                if any(a < end and b > start for a, b in invalid)
            ]
            if bridging_windows:
                logging.warning(
                    f"\t{len(bridging_windows)} waveform window(s) overlap a gap or filler "
                    f"interval: {bridging_windows}. They come from waveform sampling run "
                    "without gap-aware window selection; rerun it to replace them."
                )
        manifest_file = phy_folder / f"{SUBSET}.manifest.json"
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text())
            recording = manifest["recording"]
            recording["num_frames"] = recording["num_samples"]
            recording["num_samples"] = num_ticks
            recording["time_base"] = time_base
            recording["sample_index_coordinates"] = "elapsed_ticks"
            recording["window_bounds_coordinates"] = "elapsed_ticks"
            # Must name the time base's kind (Phy PR #1428 validates it)
            recording["frame_coordinates"] = time_base["kind"]
            recording["frame_coordinates_description"] = (
                "elapsed clock ticks, as spike_times.npy: round((clock_s - clock_start_s) "
                "* sampling_frequency_hz), with clock_s from timestamps.json; num_frames "
                "is the analyzer's frame count"
            )
            recording["valid_intervals"] = [list(v) for v in valid]
            if bridging_windows:
                recording["windows_overlapping_invalid_intervals"] = bridging_windows
            source = manifest["source_sorting"]
            source["num_spikes_in_sorting"] = source["num_spikes"]
            source["num_spikes"] = int(num_spikes - removed.size)
            source["removed_spikes_outside_valid_intervals"] = int(removed.size)
            manifest_file.write_text(json.dumps(manifest, indent=2))

    # ── params.py: time base, length and valid intervals (same as the manifest) ──
    params_text = params_text.rstrip("\n") + "\n"
    params_text += f"time_base = {time_base!r}\n"
    params_text += f"num_samples = {num_ticks}\n"
    params_text += f"valid_intervals = {[list(v) for v in valid]}\n"
    (phy_folder / "params.py").write_text(params_text)

    return None, {
        "num_ticks": num_ticks,
        "num_valid_intervals": len(valid),
        "num_invalid_intervals": len(invalid),
        "invalid_s": sum(b - a for a, b in invalid) / fs,
        "short_valid_excluded": len(short_valid),
        "short_valid_excluded_s": sum(b - a for a, b in short_valid) / fs,
        "removed_spikes": int(removed.size),
        "removed_waveforms": removed_waveforms,
        "bridging_windows": len(bridging_windows) if subset_spikes_file.is_file() else 0,
    }


def export_phy_folder(
    analyzer,
    output_folder: Path,
    sampled_waveforms: Path | None,
    timestamps_file: Path | None,
    curation_file: Path,
    copy_binary: bool,
    additional_properties: list[str],
    dtype,
    noise_file: Path | None = None,
) -> str:
    """One Phy folder: export_to_phy, the sampled waveforms if given, clock time,
    noise flags, curation.json.

    Without sampled_waveforms, the waveforms are the analyzer's random_spikes, as
    export_to_phy writes them. Returns the export notes.
    """
    to_ticks = None  # set when spike times are converted to clock ticks
    notes = ""
    export_to_phy_streamed(
        analyzer,
        output_folder,
        add_waveforms=sampled_waveforms is None,
        copy_binary=copy_binary,
        additional_properties=additional_properties,
        dtype=dtype,
        verbose=False,
    )
    if sampled_waveforms is not None:
        for subset_file in sorted(sampled_waveforms.glob(f"{SUBSET}.*")):
            shutil.copy(subset_file, output_folder / subset_file.name)
        notes += f"\n- Waveforms from {sampled_waveforms.name}.\n"
    else:
        notes += "\n- Waveforms from the analyzer's random_spikes.\n"

    # Spike times in clock time, if the timestamp alignment capsule ran;
    # otherwise they stay in frames, as before
    if timestamps_file is None:
        logging.info("\tNo timestamps file: spike_times stay in frames")
    else:
        timestamps = json.loads(timestamps_file.read_text())
        skipped, summary = convert_export_to_clock(
            output_folder, timestamps, analyzer.get_num_samples()
        )
        if skipped is None:
            to_ticks = clock_ticks(timestamps)
        # Kept with the Phy output either way (frame to clock-time mapping, gaps)
        shutil.copy(timestamps_file, output_folder / "timestamps.json")
        if skipped is None:
            note = (
                f"spike times, waveform windows and sample indices converted to "
                f"clock time from {timestamps_file.name} ({len(timestamps['gaps'])} "
                f"gap(s), {timestamps['total_gap_s'] / 3600:.2f} h); num_samples "
                f"{summary['num_ticks']:,} clock ticks, {summary['num_valid_intervals']} "
                f"valid interval(s) ({summary['num_invalid_intervals']} gap/filler "
                f"interval(s), {summary['invalid_s']:,.0f} s, excluded)"
            )
            logging.info(f"\t{note}")
            notes += f"\n- {note}.\n"
            if summary["short_valid_excluded"]:
                note = (
                    f"{summary['short_valid_excluded']} valid interval(s) shorter than "
                    f"{MIN_VALID_INTERVAL_S:g} s between gaps/filler excluded "
                    f"({summary['short_valid_excluded_s']:.3f} s in total)"
                )
                logging.warning(f"\t{note}")
                notes += f"\n- {note}.\n"
            if summary["removed_spikes"]:
                note = (
                    f"{summary['removed_spikes']:,} spike(s) inside gap/filler intervals "
                    f"removed (removed_spikes_outside_valid_intervals.csv), with "
                    f"{summary['removed_waveforms']:,} stored waveform(s)"
                )
                logging.info(f"\t{note}")
                notes += f"\n- {note}.\n"
        else:
            logging.warning(
                f"\tNot converting spike_times with {timestamps_file.name}: {skipped}. "
                "timestamps.json is in the Phy folder, but spike_times stay in frames"
            )

    # Noise (flatlining, line noise) from the noise collector: an annotation of the
    # spikes in noise for phytastic, after the clock conversion so rows match
    # spike_times.npy. Never fails the export: without it the folder has no noise files
    if noise_file is not None:
        try:
            note = add_noise_to_phy(output_folder, noise_file, to_ticks)
            logging.info(f"\t{note}")
        except Exception as e:
            logging.exception("\tNoise annotation failed")
            for name in ("noise.json", "spike_noise.npy", "cluster_noise_fraction.tsv"):
                (output_folder / name).unlink(missing_ok=True)
            note = f"noise annotation not written ({type(e).__name__}: {e})"
        notes += f"\n- {note}.\n"

    # Copy curation.json to output folder
    if curation_file.is_file():
        logging.info("\tSaving curation.json to output folder")
        shutil.copy(curation_file, output_folder / "curation.json")
    return notes


if __name__ == "__main__":
    ####### Export to phy ########
    t_export_start_all = time.perf_counter()

    args = parser.parse_args()

    SAVE_BINARY = (
        args.static_save_binary.lower() == "true"
        if args.static_save_binary
        else args.save_binary
    )
    N_JOBS = args.static_n_jobs or args.n_jobs
    N_JOBS = int(N_JOBS) if not N_JOBS.startswith("0.") else float(N_JOBS)
    PARAMS = args.params
    phy_export = (args.static_phy_export or args.phy_export or "subsampled").strip().lower()
    if phy_export not in PHY_EXPORT_MODES:
        raise ValueError(f"--phy-export must be full, subsampled or both, got {phy_export!r}")
    PHY_EXPORT = PHY_EXPORT_MODES[phy_export]

    # Use CO_CPUS/N_JOBS_EXT env variable if available
    N_JOBS_EXT = os.getenv("CO_CPUS") or os.getenv("N_JOBS_EXT")
    N_JOBS = int(N_JOBS_EXT) if N_JOBS_EXT is not None else N_JOBS

    data_process_prefix = "data_process_export_phy"

    # spawn: s3fs (recordings stored on S3) is not fork-safe
    job_kwargs = {"n_jobs": N_JOBS, "progress_bar": False, "mp_context": "spawn"}
    si.set_global_job_kwargs(**job_kwargs)

    ecephys_sorted_folders = [
        p
        for p in data_folder.iterdir()
        if p.is_dir()
        and "ecephys" in p.name
        or "behavior" in p.name
        and "sorted" in p.name
    ]

    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")
    logging.info("Running export to Phy")
    logging.info(f"\tSAVE_BINARY: {SAVE_BINARY}")
    logging.info(f"\tPHY_EXPORT: {PHY_EXPORT}")

    if len(ecephys_sorted_folders) > 0:
        # capsule mode
        assert len(ecephys_sorted_folders) == 1, "Attach one sorted asset at a time"
        ecephys_sorted_folder = ecephys_sorted_folders[0]
        postprocessed_base_folder = ecephys_sorted_folder / "postprocessed"
    elif (data_folder / "postprocessing_pipeline_output_test").is_dir():
        logging.info(
            "\n*******************\n**** TEST MODE ****\n*******************\n"
        )
        preprocessed_base_folder = data_folder / "preprocessing_pipeline_output_test"
        postprocessed_base_folder = data_folder / "postprocessing_pipeline_output_test"
        curated_base_folder = data_folder / "curation_pipeline_output_test"
    else:
        preprocessed_base_folder = data_folder
        postprocessed_base_folder = data_folder
        curated_base_folder = data_folder

    postprocessed_folders = [
        p for p in postprocessed_base_folder.iterdir() if "postprocessed_" in p.name
    ]
    for postprocessed_folder in postprocessed_folders:
        datetime_start_export = datetime.now()
        t_export_start = time.perf_counter()
        # Remove 'postprocessed_' for recording_name
        recording_name = postprocessed_folder.name[len("postprocessed_") :]
        # Remove ".zarr"
        recording_name = recording_name[: recording_name.find(".zarr")]
        export_output_process_json = (
            results_folder / f"{data_process_prefix}_{recording_name}.json"
        )
        export_output_folder = results_folder / f"phy_{recording_name}"

        try:
            # lazy: spikes stay on disk until exported; a non-lazy load holds 2
            # copies of the spike vector, which does not fit for long recordings
            analyzer = si.load_sorting_analyzer(postprocessed_folder, lazy=True)
            logging.info(f"Exporting recording: {recording_name}")
        except Exception as e:
            logging.info(
                f"Spike sorting failed on {recording_name}. Skipping export to phy "
                f"(could not load {postprocessed_folder.name}: {type(e).__name__}: {e})"
            )
            if postprocessed_folder.is_dir():
                contents = sorted(p.name for p in postprocessed_folder.iterdir())[:20]
                logging.info(f"\t{postprocessed_folder.name} contains: {contents}")
            # create an empty result file (needed for pipeline)
            export_output_folder.mkdir()
            error_file = export_output_folder / "error.txt"
            error_file.write_text(
                f"Spike sorting failed.\nCould not load {postprocessed_folder.name}: "
                f"{type(e).__name__}: {e}\n"
            )
            continue

        # Load preprocessed data
        binary_json_file = preprocessed_base_folder / f"binary_{recording_name}.json"
        preprocessed_json_file = (
            preprocessed_base_folder / f"preprocessed_{recording_name}.json"
        )
        motion_corrected_folder = preprocessed_base_folder / f"motion_{recording_name}"

        recording = None
        # Without copying the binary, Phy only gets raw data from a local binary
        # recording, never from one stored on S3: skip loading it from S3 then
        skip_recording = (
            not SAVE_BINARY
            and binary_json_file.is_file()
            and "s3://" in binary_json_file.read_text()
        )
        try:
            if skip_recording:
                logging.info("\tRecording is on S3 and not saved to binary: not loaded")
            elif binary_json_file.is_file():
                recording = si.load(
                    binary_json_file, base_folder=preprocessed_base_folder
                )
                logging.info("\tLoaded binary recording from JSON")
            else:
                recording = si.load(
                    preprocessed_base_folder / f"preprocessed_{recording_name}"
                )
            if recording is None and not skip_recording:
                try:
                    if preprocessed_json_file.is_file():
                        logging.info("\tLoading lazy recording from JSON")
                        recording = si.load(
                            preprocessed_json_file, base_folder=data_folder
                        )
                except:
                    logging.info("Could not load lazy preprocessed recording")
        except Exception as e:
            logging.info(f"Could not load recording: {e}")

        dtype = None
        if recording is not None:
            analyzer._recording = recording
        else:
            dtype = "int16"

        # load additional properties from curated folder
        label_file = curated_base_folder / f"unit_labels_{recording_name}.csv"
        additional_properties = []
        if label_file.is_file():
            # load labels
            labels_df = pd.read_csv(label_file)
            for label in labels_df.columns:
                additional_properties.append(label)
                analyzer.set_sorting_property(label, labels_df[label], save=False)
        if len(additional_properties) > 0:
            logging.info(
                f"\tAdding {len(additional_properties)} additional properties from curation labels"
            )

        if SAVE_BINARY and not (
            analyzer.has_recording() or analyzer.has_temporary_recording()
        ):
            logging.info("Cannot save binary, since recording is not available.")
            SAVE_BINARY = False

        load_extension_data_in_memory(analyzer)

        # Waveforms sampled from shared temporal windows (waveform sampling
        # capsule) if present; otherwise the analyzer's random_spikes, as before
        sampled_waveforms = None
        if PHY_EXPORT != "full":
            sampled_waveforms = find_sampled_waveforms(recording_name, analyzer)
        # (kind, waveform sampling folder or None for random_spikes, output folder)
        if PHY_EXPORT == "both" and sampled_waveforms is None:
            logging.warning(
                "\tNo usable waveform sampling output: writing phy-full only "
                "(phy-subsampled would be the same)"
            )
            exports = [("full", None, export_output_folder / BOTH_SUBFOLDERS["full"])]
        elif PHY_EXPORT == "both":
            exports = [
                (kind, waveforms, export_output_folder / BOTH_SUBFOLDERS[kind])
                for kind, waveforms in (("full", None), ("subsampled", sampled_waveforms))
            ]
        else:
            exports = [(PHY_EXPORT, sampled_waveforms, export_output_folder)]

        timestamps_file = next(
            data_folder.rglob(f"timestamps_{recording_name}.json"), None
        )
        curation_file = curated_base_folder / f"curation_{recording_name}.json"
        noise_file = find_noise_file(recording_name)
        if noise_file is not None:
            logging.info(f"\tNoise regions from {noise_file.name}")
        export_notes = ""
        for kind, waveforms, output_folder in exports:
            if waveforms is not None:
                logging.info(f"\t{output_folder.name}: sampled waveforms from {waveforms.name}")
            else:
                logging.info(f"\t{output_folder.name}: the analyzer's random_spikes waveforms")
            notes = export_phy_folder(
                analyzer,
                output_folder,
                waveforms,
                timestamps_file,
                curation_file,
                SAVE_BINARY,
                additional_properties,
                dtype,
                noise_file=noise_file,
            )
            if PHY_EXPORT == "both":
                notes = f"\n{output_folder.name}:\n{notes}"
            export_notes += notes

        t_export_end = time.perf_counter()
        elapsed_time_export = np.round(t_export_end - t_export_start, 2)

        export_process = DataProcess(
            process_type=ProcessName.EPHYS_CURATION,
            stage=ProcessStage.PROCESSING,
            name="Ephys curation",
            experimenters=["AIND Pipeline"],
            code=Code(
                url=URL,
                version=VERSION,  # either release or git commit
                parameters={},
            ),
            start_date_time=datetime_start_export,
            end_date_time=datetime_start_export
            + timedelta(seconds=np.floor(elapsed_time_export)),
            output_path=str(results_folder),
            output_parameters={"phy_export": PHY_EXPORT},
            notes=export_notes,
        )
        with open(export_output_process_json, "w") as f:
            f.write(export_process.model_dump_json(indent=3))

    t_export_end_all = time.perf_counter()
    elapsed_time_export_all = np.round(t_export_end_all - t_export_start_all, 2)
    logging.info(f"EXPORT TO PHY time: {elapsed_time_export_all}s")
