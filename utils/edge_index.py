import sys
sys.path.append('..')
import numpy as np
import networkx as nx
import logging

class EdgeIndex:
    def __init__(self, g: nx.DiGraph, seg_id_to_idx):
        self.nnode = len(g) # int
        edges = g.edges(data = True)
        # keep both topo edges (with 'weight') and spatial edges (with 'spatial_weight')
        edges = list(filter(lambda x: ('weight' in x[2]) or ('spatial_weight' in x[2]) or ('distance' in x[2]) or ('radian_delta' in x[2]), edges))
        # [(u_nodeid, v_nodeid, dict), (), ..]
        self.edges = np.array(list(map(lambda x: (seg_id_to_idx[x[0]], seg_id_to_idx[x[1]]), edges)), np.long) # [num_edges, 2]
        # basic scalar attributes (fallback to 0 if missing)
        self.tweight = np.array(list(map(lambda x: x[2].get('weight', 0.0), edges)), dtype=float) # [num_edges]
        self.sweight = np.array(list(map(lambda x: x[2].get('spatial_weight', 0.0), edges)), dtype=float) # [num_edges]
        self.distance = np.array(list(map(lambda x: x[2].get('distance', 0.0), edges)), dtype=float) # [num_edges]
        self.radian_delta = np.array(list(map(lambda x: x[2].get('radian_delta', 0.0), edges)), dtype=float) # [num_edges]

        # prefer rich edge_attr provided by loader; fallback to basic geometric weights
        custom_edge_attrs = []
        has_custom_attr = all('edge_attr' in x[2] for x in edges)
        if has_custom_attr:
            for _, _, attr in edges:
                vec = attr.get('edge_attr')
                if vec is None:
                    has_custom_attr = False
                    break
                custom_edge_attrs.append(np.asarray(vec, dtype=float))

        if has_custom_attr and len(custom_edge_attrs) > 0:
            self.eattr = np.stack(custom_edge_attrs, axis=0)
        else:
            # pack edge attributes for TransformerConv: [tweight, sweight, distance, radian_delta]
            self.eattr = np.column_stack([self.tweight, self.sweight, self.distance, self.radian_delta])

        # mapping from (src_idx, dst_idx) to edge row index for fast lookup
        self.edge_to_idx = {}
        for i, (u, v) in enumerate(self.edges):
            self.edge_to_idx[(int(u), int(v))] = i

        assert self.edges.shape[0] == self.tweight.shape[0] == self.sweight.shape[0] == self.eattr.shape[0]
        
        self.node_neighbours = None # []
        self.as_geo = None
        self.as_sem = None
        self.as_flow = None
        self.as_time_bins = None
        self.as_meta = {}


    def length(self):
        return self.edges.shape[0]


    def remove_edges(self, idxs: list):
        # idxs: 1D list
        self.edges = np.delete(self.edges, idxs, axis = 0)
        self.tweight = np.delete(self.tweight, idxs)
        self.sweight = np.delete(self.sweight, idxs)
        self.distance = np.delete(self.distance, idxs)
        self.radian_delta = np.delete(self.radian_delta, idxs)
        self.eattr = np.delete(self.eattr, idxs, axis = 0)
        if self.as_geo is not None:
            self.as_geo = np.delete(self.as_geo, idxs)
        if self.as_sem is not None:
            self.as_sem = np.delete(self.as_sem, idxs)
        if self.as_flow is not None:
            self.as_flow = np.delete(self.as_flow, idxs, axis=1)
        # invalidate caches and rebuild mapping on demand
        self.node_neighbours = None
        self._reindex_edge_mapping()
        

    def create_adj_index(self):

        self.node_neighbours = [ ([],[]) for _ in range(self.nnode) ] # [([ingress], [egress]), (), ..]

        for x, y in self.edges:
            self.node_neighbours[x][1].append(y)
            self.node_neighbours[y][0].append(x)


    def sub_edge_index(self, sub_idx):
        # see GAT_pyG.py->create_sub_adj()
        # idxL: 1D list

        if self.node_neighbours == None:
            self.create_adj_index()
        
        idx = sorted(list(set(sub_idx)))
        idx1 = []  # global node indices involved in subgraph

        sub_edge_pairs_global = [] # list of (u_global, v_global)
        for _i in idx:
            # ingress neighbours -> incoming edges (x -> _i)
            incoming = self.node_neighbours[_i][0]
            idx1.extend(incoming)
            sub_edge_pairs_global.extend( [(x, _i) for x in incoming] )

        idx1 = idx1 + idx
        idx1 = sorted(list(set(idx1))) # all involved nodes

        idx1_to_newidx = [-1] * self.nnode # dont use dict that runs very slow. use array for indexing
        for i, v in enumerate(idx1):
            idx1_to_newidx[v] = i

        # build sub edge index and sub edge attr aligned
        sub_edge_index_pairs = [(idx1_to_newidx[i], idx1_to_newidx[j]) for (i,j) in sub_edge_pairs_global]
        if len(sub_edge_index_pairs) > 0:
            sub_edge_index = np.array(sub_edge_index_pairs, np.long).T
            # gather edge attributes by original indices
            eidx = [ self.edge_to_idx.get((int(i), int(j)), -1) for (i,j) in sub_edge_pairs_global ]
            # filter out any missing mapping just in case
            valid_mask = [k >= 0 for k in eidx]
            if not all(valid_mask):
                # rare: if some edges missing mapping, drop them from both index and attrs
                sub_edge_index = sub_edge_index[:, valid_mask]
                eidx = [k for k in eidx if k >= 0]
            sub_edge_attr = self.eattr[eidx, :]
            sub_edge_ids = np.array(eidx, dtype=np.int64)
        else:
            sub_edge_index = np.empty((2,0), dtype=np.long)
            sub_edge_attr = np.empty((0, self.eattr.shape[1]), dtype=float)
            sub_edge_ids = np.empty((0,), dtype=np.int64)
        new_x_idx = idx1
        mapping_to_origin_idx = [idx1_to_newidx[_i] for _i in sub_idx]
        
        return sub_edge_index, new_x_idx, mapping_to_origin_idx, sub_edge_attr, sub_edge_ids

    def _reindex_edge_mapping(self):
        # rebuild (u,v)->idx mapping
        self.edge_to_idx = {}
        for i, (u, v) in enumerate(self.edges):
            self.edge_to_idx[(int(u), int(v))] = i

    def set_as_components(self, components: dict):
        if not components:
            return
        edge_count = self.length()
        geo = components.get('As_geo')
        sem = components.get('As_sem')
        flow = components.get('As_flow')
        if geo is None or sem is None or flow is None:
            logging.warning('As components missing required keys.')
            return
        geo = np.asarray(geo, dtype=np.float32)
        sem = np.asarray(sem, dtype=np.float32)
        flow = np.asarray(flow, dtype=np.float32)
        if geo.shape[0] != edge_count or sem.shape[0] != edge_count or flow.shape[1] != edge_count:
            logging.warning('As component shape mismatch (geo=%s, sem=%s, flow=%s, edges=%s).', geo.shape, sem.shape, flow.shape, edge_count)
            return
        self.as_geo = geo
        self.as_sem = sem
        self.as_flow = flow
        time_bins = components.get('time_bins')
        if time_bins is None:
            time_bins = list(range(flow.shape[0]))
        self.as_time_bins = list(time_bins)
        self.as_meta = components.get('meta', {})
