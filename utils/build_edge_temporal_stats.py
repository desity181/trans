import os
import logging
import pickle
from collections import defaultdict
from ast import literal_eval

import numpy as np
import pandas as pd

import sys
sys.path.append('..')
from config import Config

SECONDS_PER_DAY = 24 * 60 * 60

def resolve_num_bins(num_bins=None, mode=None):
    """Resolve the effective number of time bins based on config/mode."""
    if num_bins is not None and num_bins > 0:
        return num_bins
    mode = mode if mode is not None else getattr(Config, 'sarn_time_bin_mode', 'hour4')
    if isinstance(mode, str) and mode.lower().startswith('hour'):
        suffix = mode[4:]
        if suffix.isdigit():
            return max(1, int(suffix))
    return getattr(Config, 'sarn_edge_temporal_num_bins', 4)

def get_time_bin(timestamp, num_bins=None, mode=None, tz_offset=0):
    """Map a unix timestamp to a time bin index."""
    nbins = resolve_num_bins(num_bins, mode)
    if nbins <= 0:
        nbins = 4
    ts = int(timestamp) + int(tz_offset)
    seconds = ((ts % SECONDS_PER_DAY) + SECONDS_PER_DAY) % SECONDS_PER_DAY
    bin_width = SECONDS_PER_DAY / nbins
    idx = int(seconds // bin_width)
    return min(idx, nbins - 1)

def smooth_bins(arr):
    """Simple wrap-around smoothing (moving average) over bins."""
    if arr.size <= 1:
        return arr
    prev_vals = np.roll(arr, 1)
    next_vals = np.roll(arr, -1)
    return (prev_vals + arr + next_vals) / 3.0

def _init_stat_arrays(segment_ids, num_bins):
    zeros = np.zeros(num_bins, dtype=float)
    visit_counts = {sid: zeros.copy() for sid in segment_ids}
    speed_sum = {sid: zeros.copy() for sid in segment_ids}
    speed_cnt = {sid: zeros.copy() for sid in segment_ids}
    return visit_counts, speed_sum, speed_cnt

def _update_edge_stats(visit_counts, speed_sum, speed_cnt, seg_id, bin_idx, length, delta_t):
    if seg_id not in visit_counts:
        return
    visit_counts[seg_id][bin_idx] += 1.0
    if delta_t <= 0:
        delta_t = 1.0
    speed = length / delta_t if length > 0 else 0.0
    speed_sum[seg_id][bin_idx] += speed
    speed_cnt[seg_id][bin_idx] += 1.0

def _finalize_stats(visit_counts, speed_sum, speed_cnt, num_bins, smooth):
    eps_speed = 1e-3
    edge_stats = {}
    for seg_id in visit_counts:
        visits = visit_counts[seg_id]
        speed_counts = speed_cnt[seg_id]
        speed_totals = speed_sum[seg_id]
        with np.errstate(divide='ignore', invalid='ignore'):
            avg_speed = np.divide(speed_totals, np.maximum(speed_counts, 1.0))
        if smooth:
            avg_speed = smooth_bins(avg_speed)
        congestion = np.divide(visits, np.maximum(avg_speed, eps_speed))
        edge_stats[int(seg_id)] = {
            'avg_speed_bin': avg_speed.tolist(),
            'visit_count_bin': visits.tolist(),
            'congestion_bin': congestion.tolist()
        }
    return edge_stats

def build_edge_temporal_stats_from_mm(mm_file_path,
                                      osm_prefix,
                                      output_path=None,
                                      num_bins=None,
                                      smooth=None,
                                      save_csv=False):
    """Aggregate edge-level temporal stats from map-matched trajectories."""
    if not os.path.isfile(mm_file_path):
        raise FileNotFoundError(f"Map-matched file not found: {mm_file_path}")
    seg_file = osm_prefix + '_segment'
    if not os.path.isfile(seg_file):
        raise FileNotFoundError(f"Segment file not found: {seg_file}")

    nbins = resolve_num_bins(num_bins)
    smooth = Config.sarn_speed_smooth if smooth is None else smooth

    seg_df = pd.read_csv(seg_file, usecols=['inc_id', 'length'])
    segment_ids = seg_df['inc_id'].astype(int).tolist()
    length_lookup = seg_df.set_index('inc_id')['length'].astype(float).to_dict()

    visit_counts, speed_sum, speed_cnt = _init_stat_arrays(segment_ids, nbins)

    logging.info('Loading map-matched trajectories from %s', mm_file_path)
    df = pd.read_csv(mm_file_path, delimiter=',')
    if 'mm_edges' not in df.columns or 'mm_timestamp' not in df.columns:
        raise ValueError('Input file must contain mm_edges and mm_timestamp columns')

    df['mm_edges'] = df['mm_edges'].apply(literal_eval)
    df['mm_timestamp'] = df['mm_timestamp'].apply(literal_eval)

    tz_offset = getattr(Config, 'trajdata_timestamp_offset', 0)

    for _, row in df.iterrows():
        edges = row['mm_edges']
        timestamps = row['mm_timestamp']
        if not edges or len(edges) != len(timestamps):
            continue
        for idx, seg_id in enumerate(edges):
            if seg_id not in visit_counts:
                continue
            ts = timestamps[idx]
            bin_idx = get_time_bin(ts, num_bins=nbins, tz_offset=tz_offset)
            length = length_lookup.get(seg_id, 0.0)
            if idx < len(edges) - 1:
                delta_t = timestamps[idx + 1] - ts
            elif idx > 0:
                delta_t = ts - timestamps[idx - 1]
            else:
                delta_t = 1.0
            _update_edge_stats(visit_counts, speed_sum, speed_cnt, seg_id, bin_idx, length, delta_t)

    edge_stats = _finalize_stats(visit_counts, speed_sum, speed_cnt, nbins, smooth)

    if output_path is None or output_path == '':
        base_dir = os.path.dirname(osm_prefix)
        base_name = os.path.basename(osm_prefix)
        output_path = os.path.join(base_dir, f'{base_name}_edge_temporal_stats.pickle')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as fh:
        pickle.dump(edge_stats, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info('Edge temporal stats saved to %s', output_path)

    if save_csv:
        csv_path = os.path.splitext(output_path)[0] + '.csv'
        rows = []
        for seg_id, stats in edge_stats.items():
            rows.append({'inc_id': seg_id,
                         'avg_speed_bin': stats['avg_speed_bin'],
                         'visit_count_bin': stats['visit_count_bin'],
                         'congestion_bin': stats['congestion_bin']})
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        logging.info('Edge temporal stats CSV saved to %s', csv_path)

    return output_path