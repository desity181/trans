import argparse
import logging
import os
import pickle
import math
from typing import Dict, Any

import numpy as np

from config import Config
from utils.tool_funcs import haversine


def _angle_delta(rad1: float, rad2: float) -> float:
    delta = abs(rad1 - rad2)
    return min(delta, 2 * math.pi - delta)


def _length_similarity(len_i: float, len_j: float, lam: float) -> float:
    len_i = max(len_i, 1e-6)
    len_j = max(len_j, 1e-6)
    return math.exp(-lam * abs(math.log(len_i / len_j)))


def _distance_similarity(dist: float, thresh: float) -> float:
    capped = min(dist, thresh)
    return math.cos(0.5 * math.pi * capped / max(thresh, 1e-6))


def _angle_similarity(delta: float, thresh: float) -> float:
    capped = min(delta, thresh)
    return math.cos(0.5 * math.pi * capped / max(thresh, 1e-6))


def _lane_similarity(diff: float, lam: float) -> float:
    return math.exp(-lam * abs(diff))


def _direction_score(one_way_i: int, one_way_j: int, angle_delta: float, thresh: float) -> float:
    if one_way_i and one_way_j:
        return 1.0 if angle_delta <= thresh else 0.7
    if (not one_way_i) and (not one_way_j):
        return 0.9
    return 0.5


def _flow_similarity(val_i: float, val_j: float, gamma: float) -> float:
    return math.exp(-gamma * abs(val_i - val_j))


def compute_as_components(loader) -> Dict[str, Any]:
    cfg = Config
    seg_df = loader.segments.reset_index().set_index('inc_id')
    seg_sem = loader.segment_semantic_lookup
    seg_idx_to_id = loader.seg_idx_to_id_in_adj_seg_graph
    edges_idx = loader.edge_index.edges
    n_edges = edges_idx.shape[0]
    num_bins = loader.temporal_bin_size

    as_geo = np.zeros(n_edges, dtype=np.float32)
    as_sem = np.zeros(n_edges, dtype=np.float32)
    as_flow = np.zeros((num_bins, n_edges), dtype=np.float32)
    edge_pairs_inc = np.zeros((n_edges, 2), dtype=np.int64)

    stats = loader.edge_temporal_stats or {}
    k_cls = cfg.sarn_as_sem_kappa_cls
    lam_lane = cfg.sarn_as_sem_lambda_lane
    delta_ds = cfg.sarn_as_geo_distance_thres
    delta_as = cfg.sarn_as_geo_angle_thres
    lam_len = cfg.sarn_as_geo_lambda_len
    gamma_v = cfg.sarn_as_flow_gamma_speed
    gamma_c = cfg.sarn_as_flow_gamma_visit
    w_cls = 0.4
    w_way = 0.25
    w_lane = 0.2
    w_dir = 0.15
    weight_sum = w_cls + w_way + w_lane + w_dir

    for idx, (src_idx, dst_idx) in enumerate(edges_idx):
        seg_src = seg_idx_to_id[int(src_idx)]
        seg_dst = seg_idx_to_id[int(dst_idx)]
        edge_pairs_inc[idx] = (seg_src, seg_dst)
        src_attr = seg_df.loc[seg_src]
        dst_attr = seg_df.loc[seg_dst]

        dist = haversine(src_attr['c_lon'], src_attr['c_lat'], dst_attr['c_lon'], dst_attr['c_lat'])
        ang_delta = _angle_delta(float(src_attr['radian']), float(dst_attr['radian']))
        len_sim = _length_similarity(float(src_attr['length']), float(dst_attr['length']), lam_len)
        as_geo[idx] = np.clip((
            _distance_similarity(dist, delta_ds) +
            _angle_similarity(ang_delta, delta_as) +
            len_sim
        ) / 3.0, 0.0, 1.0)

        src_sem = seg_sem.loc[seg_src]
        dst_sem = seg_sem.loc[seg_dst]
        sem_cls = math.exp(-abs(float(src_sem['highway_cls']) - float(dst_sem['highway_cls'])) / max(k_cls, 1e-6))
        same_way = cfg.sarn_as_sem_dir_sameway_bonus if len(set(src_sem['way_ids']).intersection(dst_sem['way_ids'])) > 0 else 0.0
        sem_lane = _lane_similarity(float(src_sem['lanes']) - float(dst_sem['lanes']), lam_lane)
        sem_dir = _direction_score(int(src_sem['one_way_flag']), int(dst_sem['one_way_flag']), ang_delta, delta_as)
        as_sem[idx] = np.clip((w_cls * sem_cls + w_way * same_way + w_lane * sem_lane + w_dir * sem_dir) / weight_sum, 0.0, 1.0)

        src_stats = stats.get(seg_src, {})
        dst_stats = stats.get(seg_dst, {})
        speeds_src = src_stats.get('avg_speed_bin') or [0.0] * num_bins
        speeds_dst = dst_stats.get('avg_speed_bin') or [0.0] * num_bins
        visits_src = src_stats.get('visit_count_bin') or [0.0] * num_bins
        visits_dst = dst_stats.get('visit_count_bin') or [0.0] * num_bins

        for b in range(num_bins):
            v_i = speeds_src[b] if b < len(speeds_src) else 0.0
            v_j = speeds_dst[b] if b < len(speeds_dst) else 0.0
            c_i = visits_src[b] if b < len(visits_src) else 0.0
            c_j = visits_dst[b] if b < len(visits_dst) else 0.0
            fv = _flow_similarity(v_i, v_j, gamma_v)
            fc = _flow_similarity(c_i, c_j, gamma_c)
            as_flow[b, idx] = np.clip(0.5 * (fv + fc), 0.0, 1.0)

    return {
        'edge_pairs_idx': edges_idx.copy(),
        'edge_pairs_inc': edge_pairs_inc,
        'As_geo': as_geo,
        'As_sem': as_sem,
        'As_flow': as_flow,
        'time_bins': list(range(num_bins)),
        'meta': {
            'dataset': Config.dataset_prefix,
            'alpha': Config.sarn_as_alpha,
            'beta': Config.sarn_as_beta,
            'gamma': Config.sarn_as_gamma,
            'delta_ds': delta_ds,
            'delta_as': delta_as,
            'lambda_len': lam_len,
            'kappa_cls': k_cls,
            'lambda_lane': lam_lane,
            'gamma_v': gamma_v,
            'gamma_c': gamma_c,
        }
    }


def build_as_matrix_from_loader(loader, output_path: str = None, return_data: bool = False):
    data = compute_as_components(loader)
    if output_path is None or output_path == '':
        output_path = os.path.join(Config.root_dir, 'data', f'{Config.dataset_prefix}_as_matrix.pickle')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as fh:
        pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logging.info('As(t) matrix saved to %s', output_path)
    if return_data:
        return data
    return output_path


def _parse_args():
    parser = argparse.ArgumentParser(description='Build As(t) similarity components')
    parser.add_argument('--dataset', type=str, default='SF', help='Dataset key (e.g., SF)')
    parser.add_argument('--output', type=str, default='', help='Output pickle path')
    return parser.parse_args()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='[%(filename)s:%(lineno)d] %(message)s')
    args = _parse_args()
    Config.update({'dataset': args.dataset})
    from utils.osm_loader import OSMLoader
    loader = OSMLoader(Config.dataset_path, schema='SARN', load_as_matrix=False)
    loader.load_data()
    build_as_matrix_from_loader(loader, args.output or Config.sarn_as_stats_path)
