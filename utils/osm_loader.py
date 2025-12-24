import sys
sys.path.append('..')
import os
import time
import logging
import pickle
import re
from ast import literal_eval
import pandas as pd
import numpy as np
import networkx as nx
import math
import torch

from config import Config as Config
from utils import cell
sys.modules['cell'] = cell
from cell import CellSpace
from utils.tool_funcs import haversine_np 
from utils.edge_index import EdgeIndex


class OSMLoader:

    def __init__(self, osm_raw_file, schema = '', load_temporal_stats: bool = True, load_as_matrix: bool = True):
        self.schema = schema
        self.load_temporal_stats = load_temporal_stats
        self.load_as_matrix = load_as_matrix

        self.osm_raw_file = osm_raw_file
        self.node_file = osm_raw_file + '_node'
        self.segment_file = osm_raw_file + '_segment'
        self.way_file = osm_raw_file + '_way'
        self.adj_segment_file = osm_raw_file + '_adjsegment'
        self.cellspace_file = osm_raw_file + '_cellspace_info.pickle'
        self.segment_middistance_file = osm_raw_file + '_segment_middistance_ndarray.pickle'
        self.segment_middistance_idxmap_file = osm_raw_file + '_segment_middistance_ndarray_idxmap.pickle'

        self.temporal_bin_size = getattr(Config, 'sarn_edge_temporal_num_bins', 4)
        self.edge_temporal_metrics = ('avg_speed_bin', 'visit_count_bin', 'congestion_bin')

        
        self.nodes = None # DataFrame; all intersection nodes on road network;
        self.segments = None # DataFrame; all segments on road network; several segments form a way (real road)
        self.ways = None # DataFrame; all ways (real road) on road network;
        
        self.adj_segments = None # DataFrame; relations of adjacent segments;
        self.adj_segments_graph = None # DiGraph; adjacent segment graph

        self.cellspace = None
        self.cell_distance_dic = {} # (cell_id_1, cell_id_2) -> mid_point_dis

        self.seg_startendid_to_incid = None
        self.seg_incid_to_startendid = None

        self.seg_dis_matrix = None # distance matrix
        self.seg_dis_matrix_segid_indices = None
        self.edge_temporal_stats = {}
        self.as_data = None


    def __str__(self):
        return ''

    
    def load_data(self):
        if self.osm_raw_file == '':
            return -1
        _time = time.time()

        #======== basis for all =========
        self.nodes = pd.read_csv(self.node_file, delimiter = ',', index_col = 'node_id')
        
        self.segments = pd.read_csv(self.segment_file, delimiter = ',', index_col = ['s_id','e_id'])
        self.segments.way_ids = self.segments.way_ids.apply(literal_eval)
        
        self.ways = pd.read_csv(self.way_file, delimiter = ',', index_col = 'way_id')
        self.ways.node_ids = self.ways.node_ids.apply(literal_eval)
        
        self.adj_segments = pd.read_csv(self.adj_segment_file, delimiter = ',')

        self.cellspace = pickle.load(open(self.cellspace_file, 'rb'))

        # (2653532349, 2653532346) -> {'inc_id': 15643}
        self.seg_startendid_to_incid = self.segments[['inc_id']].to_dict(orient = 'index')
        # 100 -> {'s_id': 276558558, 'e_id': 314623102}
        self.seg_incid_to_startendid = self.segments.reset_index().set_index('inc_id')[['s_id','e_id']].to_dict(orient = 'index')


        #======== more data processing =========

        # segment features
        _way_codes, _ = pd.factorize(self.segments.way_ids.map(lambda x: x[0]))
        self.segments['wayid_code'] = _way_codes

        _seg_codes, _ = pd.factorize(self.segments.inc_id)
        self.segments['segid_code'] = _seg_codes

        self.segments['length_code'] = (self.segments.length / Config.sarn_seg_length_unit).astype('int64')

        self.segments['radian_code'] = (self.segments.radian / Config.sarn_seg_radian_unit).astype('int64')

        # add lat and lon code 
        _lon_unit = 50 * Config.dataset_lon2Euc_unit # 50 meters
        _lat_unit = 50 * Config.dataset_lat2Euc_unit
        cellspace_finegrained = CellSpace(_lon_unit, _lat_unit, self.cellspace.lon_min, self.cellspace.lat_min, \
                                            self.cellspace.lon_max, self.cellspace.lat_max)
        self.segments['s_lon_code'] = ((self.segments.s_lon - cellspace_finegrained.lon_min) / cellspace_finegrained.lon_unit).astype('int64')
        self.segments['s_lat_code'] = ((self.segments.s_lat - cellspace_finegrained.lat_min) / cellspace_finegrained.lat_unit).astype('int64')
        self.segments['e_lon_code'] = ((self.segments.e_lon - cellspace_finegrained.lon_min) / cellspace_finegrained.lon_unit).astype('int64')
        self.segments['e_lat_code'] = ((self.segments.e_lat - cellspace_finegrained.lat_min) / cellspace_finegrained.lat_unit).astype('int64')

        # self.segments.lanes.loc[self.segments.lanes == 'NG'] = 0
        self.segments.loc[(self.segments.lanes =='NG'), 'lanes'] = 0
        self.segments.lanes = self.segments.lanes.astype('int32')

        # enrich per-segment semantics for downstream edge attributes (after lane cleanup)
        self._augment_segment_semantics()

        # cellid of segment base on self.cellspace # caution, we have multiple cellspaces, ~= 1000meters
        if self.schema == 'SARN':
            _lon_unit = Config.dataset_lon2Euc_unit * Config.sarn_moco_multi_queue_cellsidelen
            _lat_unit = Config.dataset_lat2Euc_unit * Config.sarn_moco_multi_queue_cellsidelen
            self.cellspace = CellSpace(_lon_unit, _lat_unit, self.cellspace.lon_min, self.cellspace.lat_min, \
                                            self.cellspace.lon_max, self.cellspace.lat_max)
            self.segments['c_cellid'] = self.segments[['c_lon','c_lat']].apply(lambda x: self.cellspace.get_cell_id_by_point(*x), axis=1)
            Config.sarn_moco_each_queue_size = math.ceil(Config.sarn_moco_total_queue_size / \
                                                    (self.cellspace.lon_size * self.cellspace.lat_size))

        # counting for Embedding constructor
        self.count_wayid_code = len(np.unique(self.segments['wayid_code'].values))
        self.count_segid_code = len(np.unique(self.segments['segid_code'].values))
        self.count_highway_cls = self.segments['highway_cls'].max() + 1
        self.count_length_code = self.segments['length_code'].max() + 1
        self.count_radian_code = self.segments['radian_code'].max() + 1
        self.count_s_lon_code = max(self.segments['s_lon_code'].max(), self.segments['e_lon_code'].max()) + 1
        self.count_s_lat_code = max(self.segments['s_lat_code'].max(), self.segments['e_lat_code'].max()) + 1
        self.count_lanes = self.segments['lanes'].max() + 1 # HRNR uses only

        # time-of-day code per segment (0-23). If traj datasets exist with mm_timestamp, we
        # can approximate a dominant hour per segment by sampling; otherwise default to 0.
        # For simplicity and determinism here, we set all segments to 0 unless a precomputed
        # column exists in segments.
        if 'time_code' not in self.segments.columns:
            self.segments['time_code'] = 0
        self.count_time_code = int(max(self.segments['time_code'].max(), 23)) + 1

        # connected graph
        # 1. read adjacent segment graph from files
        # 2. add segment features to the adjacent graph
        # 3. verify connectness of graph, remove small subgraphs, create strongly/weakly? connected graph 
        self.adj_segments_graph = nx.from_pandas_edgelist(self.adj_segments, \
                        's_id', 'e_id', edge_attr = True, create_using = nx.DiGraph())
        segment_attr_dicts = self.segments.reset_index().set_index('inc_id')[:].to_dict(orient = 'index')
        # https://networkx.org/documentation/stable/reference/generated/networkx.classes.function.set_node_attributes.html
        nx.set_node_attributes(self.adj_segments_graph, segment_attr_dicts)
        # connected graph
        # https://www.cnblogs.com/wushaogui/p/9204797.html
        adjsegs_subgraphs = sorted(nx.weakly_connected_components(self.adj_segments_graph), key = len, reverse = True)
        adjsegs_remove_nodes = set.union(*adjsegs_subgraphs[1: ])
        logging.debug('adj_segments_graph subgraphs={}, #remove_nodes={}'.format([len(x) for x in adjsegs_subgraphs], len(adjsegs_remove_nodes)))
        self.adj_segments_graph.remove_nodes_from(adjsegs_remove_nodes)
        logging.debug('adj_segments_graph. #nodes={}, #edge={}'.format( \
                        len(self.adj_segments_graph), self.adj_segments_graph.number_of_edges()))
        
        if self.schema == 'SARN':
            # 1. create distance-and-radian weighted segment graph. (dont add to many edge attributes)
            # 2. combine edge atrributes of spatial_segments_graph into self.adj_segments_graph
            spatial_segments_graph = self.__create_spatial_weighted_seg_graph()
            self.adj_segments_graph.add_edges_from(spatial_segments_graph.edges(data=True))

        # after all adj_segments_graph related operations. sorted
        self.segid_in_adj_segments_graph = sorted(list(self.adj_segments_graph.nodes()))
        self.seg_id_to_idx_in_adj_seg_graph = dict()
        self.seg_idx_to_id_in_adj_seg_graph = [-1] * len(self.segid_in_adj_segments_graph)
        for _idx, _id in enumerate(self.segid_in_adj_segments_graph):
            self.seg_id_to_idx_in_adj_seg_graph[_id] = _idx
            self.seg_idx_to_id_in_adj_seg_graph[_idx] = _id

        # attach semantic/temporal edge attributes before building EdgeIndex helper
        if self.load_temporal_stats:
            self.edge_temporal_stats = self._load_edge_temporal_stats()
        else:
            self.edge_temporal_stats = {}
        self._attach_edge_attributes()

        self.edge_index = EdgeIndex(self.adj_segments_graph, self.seg_id_to_idx_in_adj_seg_graph)
        if Config.sarn_use_as and self.load_as_matrix:
            self.as_data = self._load_as_matrices()
            if self.as_data:
                self.edge_index.set_as_components(self.as_data)

        # segment features
        # self.seg_feats has dependency on self.segid_in_adj_segments_graph
        # , so dont move this part up
        _feat_columns = ['wayid_code', 'segid_code', 'highway_cls', 'length_code', \
                        'radian_code', 's_lon_code', 's_lat_code', 'e_lon_code', 'e_lat_code', \
                        'lanes', 'time_code']
        self.seg_feats = self.segments.reset_index().set_index('inc_id')[_feat_columns]
        self.seg_feats = torch.tensor(self.seg_feats.loc[self.segid_in_adj_segments_graph].values, dtype = torch.long, device = Config.device) # [N, n_feat_columns]

        logging.debug("seg_feats statistics: min={}, max={}".format( \
                        torch.min(self.seg_feats, dim = 0)[0].tolist(), \
                        torch.max(self.seg_feats, dim = 0)[0].tolist()))
   
        logging.info('osm_data load ended. @={:.3f}, #nodes={}, #segments={}, #ways={}, '
                        '#nodes_in_adj_seg={}, #edges_in_adj_seg={}'.format( \
                        time.time() - _time, self.nodes.shape[0], self.segments.shape[0], 
                        self.ways.shape[0], len(self.segid_in_adj_segments_graph), 
                        self.adj_segments_graph.number_of_edges()))

    def _augment_segment_semantics(self):
        """Derive additional per-segment attributes needed for edge_attr construction."""
        way_one_way_map = self.ways['one_way'].to_dict()

        def _lookup_one_way(way_ids):
            for wid in way_ids:
                if wid in way_one_way_map:
                    val = str(way_one_way_map[wid]).strip().lower()
                    return 1 if val in {'1', 'yes', 'true'} else 0
            return 0

        def _parse_maxspeed(value):
            if isinstance(value, (int, float)):
                return float(value)
            if not isinstance(value, str):
                return 0.0
            value = value.strip()
            if not value or value == 'NG':
                return 0.0
            match = re.search(r'\d+(?:\.\d+)?', value)
            return float(match.group(0)) if match else 0.0

        self.segments['one_way_flag'] = self.segments.way_ids.apply(_lookup_one_way).astype('int32')
        self.segments['bridge_flag'] = (self.segments.bridge.apply(lambda v: 0 if str(v) == 'NG' else 1)).astype('int32')
        self.segments['maxspeed_value'] = self.segments.maxspeed.apply(_parse_maxspeed).astype('float32')
        self.segment_semantic_lookup = self.segments.reset_index().set_index('inc_id')[
            ['radian', 'length', 'highway_cls', 'lanes', 'one_way_flag', 'bridge_flag', 'maxspeed_value', 'way_ids']
        ]

    def _attach_edge_attributes(self):
        """Attach combined geometric/semantic/temporal attributes to every edge in adj graph."""
        traj_stats = self.edge_temporal_stats if self.edge_temporal_stats else {}
        for u, v, data in self.adj_segments_graph.edges(data=True):
            data['edge_attr'] = self._compose_edge_attr(u, v, data, traj_stats)
        if self.adj_segments_graph.number_of_edges() > 0:
            sample_edge = next(iter(self.adj_segments_graph.edges(data=True)))
            attr_vec = sample_edge[2].get('edge_attr', [])
            self.edge_attr_dim = len(attr_vec)
        else:
            self.edge_attr_dim = 0

    def _compose_edge_attr(self, src_seg_id, dst_seg_id, edge_data, traj_stats):
        src_attr = self.segment_semantic_lookup.loc[src_seg_id]
        dst_attr = self.segment_semantic_lookup.loc[dst_seg_id]

        def _angle_delta(a, b):
            delta = abs(a - b)
            return min(delta, 2 * math.pi - delta)

        src_len = float(src_attr['length']) if src_attr['length'] > 0 else 1e-6
        dst_len = float(dst_attr['length']) if dst_attr['length'] > 0 else 1e-6
        base_features = [
            _angle_delta(float(src_attr['radian']), float(dst_attr['radian'])),
            dst_len / max(src_len, 1e-6),
            float(src_attr['highway_cls']),
            float(dst_attr['highway_cls']),
            abs(float(src_attr['highway_cls']) - float(dst_attr['highway_cls'])),
            float(src_attr['lanes']),
            float(dst_attr['lanes']),
            abs(float(src_attr['lanes']) - float(dst_attr['lanes'])),
            float(src_attr['one_way_flag']),
            float(dst_attr['one_way_flag']),
            1.0 if len(set(src_attr['way_ids']).intersection(dst_attr['way_ids'])) > 0 else 0.0,
            float(src_attr['bridge_flag']),
            float(dst_attr['bridge_flag']),
            float(src_attr['maxspeed_value']),
            float(dst_attr['maxspeed_value']),
            abs(float(src_attr['maxspeed_value']) - float(dst_attr['maxspeed_value'])),
        ]

        base_features.extend([
            float(edge_data.get('weight', 0.0)),
            float(edge_data.get('spatial_weight', 0.0)),
            float(edge_data.get('distance', 0.0)),
            float(edge_data.get('radian_delta', 0.0)),
        ])

        temporal_features = self._compose_temporal_features(dst_seg_id, traj_stats)
        return np.asarray(base_features + temporal_features, dtype=np.float32)

    def _compose_temporal_features(self, seg_id, traj_stats):
        metrics = self.edge_temporal_metrics
        num_bins = self.temporal_bin_size
        stats = traj_stats.get(seg_id, {})
        feature_list = []
        for key in metrics:
            values = stats.get(key)
            if values is None:
                feature_list.extend([0.0] * num_bins)
            else:
                clipped = list(values)[:num_bins]
                if len(clipped) < num_bins:
                    clipped.extend([0.0] * (num_bins - len(clipped)))
                feature_list.extend([float(v) for v in clipped])
        return feature_list

    def _load_edge_temporal_stats(self):
        """Load trajectory-derived per-segment statistics if available."""
        stats_path = getattr(Config, 'sarn_edge_temporal_stats_path', '')
        auto_path = os.path.join(Config.root_dir, 'data', '{}_edge_temporal_stats.pickle'.format(Config.dataset_prefix))
        candidate_paths = [p for p in [stats_path, auto_path] if p]

        for path in candidate_paths:
            if os.path.isfile(path):
                try:
                    with open(path, 'rb') as fh:
                        stats = pickle.load(fh)
                        logging.info('Loaded edge temporal stats from %s', path)
                        return stats
                except Exception as exc:
                    logging.warning('Failed to load edge temporal stats from %s (%s). Falling back to zeros.', path, exc)

        target_path = candidate_paths[0] if candidate_paths else auto_path
        stats = self._auto_build_edge_temporal_stats(target_path)
        if stats:
            return stats

        logging.warning('Edge temporal stats file not found. Edge attributes will use zero temporal bins.')
        return {}

    def _auto_build_edge_temporal_stats(self, target_path):
        source = getattr(Config, 'sarn_edge_temporal_source', '')
        if not source:
            logging.warning('Config.sarn_edge_temporal_source not set. Cannot auto-build temporal stats.')
            return {}
        if not os.path.isfile(source):
            logging.warning('Edge temporal source %s not found. Cannot auto-build temporal stats.', source)
            return {}
        try:
            from utils.build_edge_temporal_stats import build_edge_temporal_stats_from_mm
            build_edge_temporal_stats_from_mm(source, self.osm_raw_file,
                                              output_path=target_path,
                                              num_bins=self.temporal_bin_size,
                                              smooth=Config.sarn_speed_smooth)
            with open(target_path, 'rb') as fh:
                stats = pickle.load(fh)
            logging.info('Auto-generated edge temporal stats at %s', target_path)
            return stats
        except Exception as exc:
            logging.error('Auto-building edge temporal stats failed: %s', exc)
            return {}

    def _load_as_matrices(self):
        stats_path = getattr(Config, 'sarn_as_stats_path', '')
        auto_path = os.path.join(Config.root_dir, 'data', f'{Config.dataset_prefix}_as_matrix.pickle')
        candidate_paths = [p for p in [stats_path, auto_path] if p]
        for path in candidate_paths:
            if not path or not os.path.isfile(path):
                continue
            try:
                with open(path, 'rb') as fh:
                    data = pickle.load(fh)
                if self._validate_as_data(data):
                    logging.info('Loaded As(t) matrices from %s', path)
                    return data
            except Exception as exc:
                logging.warning('Failed to load As matrix from %s (%s).', path, exc)
        logging.warning('As matrix file not found. Attempting to auto-build at %s', auto_path)
        return self._auto_build_as_matrices(auto_path)

    def _validate_as_data(self, data):
        if not isinstance(data, dict):
            return False
        edge_total = self.edge_index.length() if hasattr(self, 'edge_index') else 0
        geo = data.get('As_geo')
        sem = data.get('As_sem')
        flow = data.get('As_flow')
        if geo is None or sem is None or flow is None:
            logging.warning('As matrix missing required keys (As_geo/As_sem/As_flow).')
            return False
        try:
            if len(geo) != edge_total or len(sem) != edge_total or flow.shape[1] != edge_total:
                logging.warning('As matrix size mismatch with current edge index (edge_total=%d).', edge_total)
                return False
        except Exception as exc:
            logging.warning('Invalid As matrix structure: %s', exc)
            return False
        return True

    def _auto_build_as_matrices(self, target_path):
        try:
            from utils.build_as_matrix import build_as_matrix_from_loader
        except ImportError as exc:
            logging.error('Cannot import build_as_matrix utility (%s).', exc)
            return {}
        try:
            data = build_as_matrix_from_loader(self, target_path, return_data=True)
            logging.info('Auto-generated As matrices at %s', target_path)
            return data
        except Exception as exc:
            logging.error('Auto-building As matrices failed: %s', exc)
            return {}

    def __create_spatial_weighted_seg_graph(self):
        # dont use self.cellspace here, because we may use a fine-grained cell space to represent lonlat.
        # For simplicity, we can create a new cellspace that the unit size 
        # is equal to Config.sarn_seg_weight_distance_thres, which will not slow down the program.

        _time = time.time()

        # ['inc_id_x', 'inc_id_y', 'distance', 'radian_delta', 'distance_weight', 'radian_weight', 'spatial_weight']
        all_seg_pairs = pd.DataFrame() 

        # create cellspace for 
        _lon_unit = Config.sarn_seg_weight_distance_thres * Config.dataset_lon2Euc_unit
        _lat_unit = Config.sarn_seg_weight_distance_thres * Config.dataset_lat2Euc_unit
        cs = CellSpace(_lon_unit, _lat_unit, self.cellspace.lon_min, self.cellspace.lat_min, \
                        self.cellspace.lon_max, self.cellspace.lat_max)

        all_cell_pairs = cs.all_neighbour_cell_pairs_permutated() # all legal neighbouring cell pairs
        segs = self.segments[['inc_id','c_lon','c_lat','radian']].copy()
        segs.loc[:, 'c_cellid_tmp'] = segs.loc[:,['c_lon','c_lat']].apply(lambda x: cs.get_cell_id_by_point(*x), axis=1)

        for ((i_lon_1, i_lat_1), (i_lon_2, i_lat_2)) in all_cell_pairs:
            cell_id_1 = cs.get_cell_id(i_lon_1, i_lat_1)
            cell_id_2 = cs.get_cell_id(i_lon_2, i_lat_2)

            segs_in_cell_1 = segs[segs['c_cellid_tmp'] == cell_id_1]
            segs_in_cell_2 = segs[segs['c_cellid_tmp'] == cell_id_2]

            segs_pairs = segs_in_cell_1[['inc_id','c_lon','c_lat','radian']].merge(segs_in_cell_2[['inc_id','c_lon','c_lat','radian']], how='cross')
            segs_pairs['distance'] = haversine_np(segs_pairs['c_lon_x'].values, segs_pairs['c_lat_x'].values, \
                                                    segs_pairs['c_lon_y'].values, segs_pairs['c_lat_y'].values)
            # remove all <seg_i, seg_i> self connections, distance thres, radian thres
            segs_pairs = segs_pairs[ (segs_pairs['distance'] <= Config.sarn_seg_weight_distance_thres) \
                                    & (segs_pairs['distance'] > 0) ]
            segs_pairs['radian_delta'] = np.abs(segs_pairs['radian_x'] - segs_pairs['radian_y'])
            segs_pairs = segs_pairs[ segs_pairs['radian_delta'] <= Config.sarn_seg_weight_radian_delta_thres ]
            segs_pairs = segs_pairs[['inc_id_x', 'inc_id_y', 'distance', 'radian_delta']]

            all_seg_pairs = pd.concat([all_seg_pairs, segs_pairs], axis = 0, ignore_index = True)

        # calculate distance weight and radian weight
        all_seg_pairs['distance_weight'] = np.cos(0.5 * np.pi * all_seg_pairs['distance'] / Config.sarn_seg_weight_distance_thres)
        all_seg_pairs['radian_weight'] = np.cos(0.5 * np.pi * all_seg_pairs['radian_delta'] / Config.sarn_seg_weight_radian_delta_thres)
        all_seg_pairs['spatial_weight'] = (all_seg_pairs['distance_weight'] + all_seg_pairs['radian_weight']) / 2
        
        # duplicate alone diagonal
        all_seg_pairs = pd.concat([all_seg_pairs, all_seg_pairs.rename(columns={'inc_id_x':'inc_id_y', 'inc_id_y':'inc_id_x'})], \
                                    axis = 0, ignore_index = True)
        
        # randomly sampling remove to allow the spatial_segments_graph
        # , having the same edge to self.adj_semgnts_graph 
        all_seg_pairs = all_seg_pairs.sample(n = self.adj_segments_graph.number_of_edges(),
                                            replace = False, weights = 'spatial_weight', 
                                            axis = 0)

        # convert to nx.graph
        spatial_segments_graph = nx.from_pandas_edgelist(all_seg_pairs, \
                                            'inc_id_x', 'inc_id_y', \
                                            edge_attr = True, create_using = nx.DiGraph())
        
        segs_remove_nodes = set(spatial_segments_graph.nodes).difference(set(self.adj_segments_graph.nodes))
        spatial_segments_graph.remove_nodes_from(segs_remove_nodes)
        segs_add_nodes = set(self.adj_segments_graph.nodes).difference(set(spatial_segments_graph.nodes))
        spatial_segments_graph.add_nodes_from(segs_add_nodes)
        logging.debug('spatial_adj_segments_graph #remove_nodes={}, #add_nodes={}'.format(len(segs_remove_nodes), len(segs_add_nodes)))

        # both graph should be have same number of nodes, even same nodes.
        # we have a loose assertion here. # TODO
        assert len(self.adj_segments_graph) == len(spatial_segments_graph) 
        
        logging.info('spatial_adj_segments_graph. #nodes={}, #edge={}, @={:.3f}'.format( \
                        len(spatial_segments_graph), spatial_segments_graph.number_of_edges(), \
                        time.time() - _time))

        return spatial_segments_graph
