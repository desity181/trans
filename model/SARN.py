import sys
sys.path.append('..')

import logging
import time
import copy
import random
import typing
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
import numpy as np
import pickle
from scipy.sparse import coo_matrix

from config import Config as Config
from utils import tool_funcs
from utils.osm_loader import OSMLoader
from utils.edge_index import EdgeIndex
from model.base import BaseEncoder
from model.moco_multi import MoCo as MoCoMultiQ
from model.feat_embedding import FeatEmbedding


class SARN(BaseEncoder):
    def __init__(self):
        self.osm_data = OSMLoader(Config.dataset_path, schema = 'SARN')
        self.osm_data.load_data()
        
        self.seg_feats = self.osm_data.seg_feats
        self.checkpoint_path = '{}/exp/snapshots/{}_SARN_best{}.pkl'.format(Config.root_dir, Config.dataset_prefix, Config.dumpfile_uniqueid)
        self.embs_path = '{}/exp/snapshots/{}_SARN_best_embs{}.pickle'.format(Config.root_dir, Config.dataset_prefix, Config.dumpfile_uniqueid)
        
        self.feat_emb = FeatEmbedding(self.osm_data.count_wayid_code,
                                    self.osm_data.count_segid_code,
                                    self.osm_data.count_highway_cls,
                                    self.osm_data.count_length_code,
                                    self.osm_data.count_radian_code,
                                    self.osm_data.count_s_lon_code,
                                    self.osm_data.count_s_lat_code,
                                    ntime_code=self.osm_data.count_time_code).to(Config.device)

        edge_dim = self.osm_data.edge_index.eattr.shape[1] if self.osm_data.edge_index.eattr.size > 0 else 4
        self.as_enabled = Config.sarn_use_as and self.osm_data.edge_index.as_geo is not None
        flow = getattr(self.osm_data.edge_index, 'as_flow', None)
        if isinstance(flow, np.ndarray) and flow.ndim == 2 and flow.shape[0] > 0:
            self.as_num_bins = flow.shape[0]
        else:
            self.as_num_bins = max(1, getattr(Config, 'sarn_edge_temporal_num_bins', 1))
        self.as_eval_time_bin = self._resolve_time_bin(getattr(Config, 'sarn_as_eval_time_bin', 0))

        self.model = MoCoMultiQ(nfeat = Config.sarn_seg_feat_dim,
                                nemb = Config.sarn_embedding_dim, 
                                nout = Config.sarn_out_dim,
                                queue_size = Config.sarn_moco_each_queue_size,
                                nqueue = self.osm_data.cellspace.lon_size * self.osm_data.cellspace.lat_size,
                    temperature = Config.sarn_moco_temperature,
                    edge_dim = edge_dim,
                    use_as_bias = self.as_enabled,
                    as_bias_scale = Config.sarn_as_bias_scale).to(Config.device)

        sem_out_dim = self.osm_data.count_highway_cls + 3
        self.semantic_head = nn.Sequential(
            nn.Linear(Config.sarn_embedding_dim, Config.sarn_embedding_dim),
            nn.GELU(),
            nn.Linear(Config.sarn_embedding_dim, sem_out_dim)
        ).to(Config.device)

        self.flow_head = nn.Sequential(
            nn.Linear(Config.sarn_embedding_dim, Config.sarn_embedding_dim),
            nn.ReLU(),
            nn.Linear(Config.sarn_embedding_dim, 3)
        ).to(Config.device)

        logging.info('[Moco] total_queue_size={:.0f}, multi_side_length={:.0f}, '
                        'multi_nqueues={}*{}, each_queue_size={}, real_total={}, local_weight={:.2f}' \
                    .format(Config.sarn_moco_total_queue_size, \
                            Config.sarn_moco_multi_queue_cellsidelen, \
                            self.osm_data.cellspace.lon_size, \
                            self.osm_data.cellspace.lat_size, \
                            Config.sarn_moco_each_queue_size, \
                            Config.sarn_moco_each_queue_size * self.osm_data.cellspace.lon_size * self.osm_data.cellspace.lat_size, \
                            Config.sarn_moco_loss_local_weight))
        
        self.t_edge_as_bias = None
        if Config.task_encoder_mode == 'finetune':
            self.t_edge_index = copy.deepcopy(self.osm_data.edge_index.edges.T)
            self.t_edge_index = torch.tensor(self.t_edge_index, dtype = torch.long, device = Config.device)
            # full graph edge attributes
            self.t_edge_attr = torch.tensor(self.osm_data.edge_index.eattr, dtype = torch.float32, device = Config.device)
            if self.as_enabled:
                self.t_edge_as_bias = self._build_full_as_bias(self.osm_data.edge_index, self.as_eval_time_bin)

        self.seg_id_to_idx = self.osm_data.seg_id_to_idx_in_adj_seg_graph
        self.seg_idx_to_id = self.osm_data.seg_idx_to_id_in_adj_seg_graph
        self.seg_id_to_cellid = dict(self.osm_data.segments.reset_index()[['inc_id','c_cellid']].values.tolist()) # contains those not legal segments
        self.seg_idx_to_cellid = [-1] * len(self.seg_idx_to_id)
        for _id, _cellid in self.seg_id_to_cellid.items():
            _idx = self.seg_id_to_idx.get(_id, -1)
            if _idx >= 0:
                self.seg_idx_to_cellid[_idx] = _cellid
        assert sum(filter(lambda x: x < 0, self.seg_idx_to_cellid)) == 0


    def train(self):
        # init model, loss, ...
        # create adj
        # 1. each epoch
        #   generate augmented graph (adj) 
        # 2. each batch
        #   select a batch nodes in whole graph
        #   generate sub_adj, then sub_adj -> sub_edge_index
        #   train

        training_starttime = time.time()
        training_gpu_usage = training_ram_usage = 0.0
        logging.info("[Training] START! timestamp={:.0f}".format(training_starttime))
        torch.autograd.set_detect_anomaly(True)
        
        optimizer = torch.optim.Adam(
            list(self.model.parameters()) +
            list(self.feat_emb.parameters()) +
            list(self.semantic_head.parameters()) +
            list(self.flow_head.parameters()),
            lr = Config.sarn_learning_rate,
            weight_decay = Config.sarn_learning_weight_decay)
        
        best_loss_train = 100000
        best_epoch = 0
        bad_counter = 0
        bad_patience = Config.sarn_training_bad_patience

        for i_ep in range(Config.sarn_epochs):
            _time_ep = time.time()
            loss_ep = []
            train_gpu = []
            train_ram = []

            self.feat_emb.train()
            self.model.train()
            self.semantic_head.train()
            self.flow_head.train()

            if Config.sarn_learning_rated_adjusted:
                tool_funcs.adjust_learning_rate(optimizer, Config.sarn_learning_rate, i_ep, Config.sarn_epochs)
            
            # drop edges from edge_index
            edge_index_1 = copy.deepcopy(self.osm_data.edge_index)
            edge_index_1 = graph_aug_edgeindex(edge_index_1)

            edge_index_2 = copy.deepcopy(self.osm_data.edge_index)
            edge_index_2 = graph_aug_edgeindex(edge_index_2)

            for i_batch, batch in enumerate(self.__train_data_generator_batchi(edge_index_1, edge_index_2, shuffle = True)):
                _time_batch = time.time()
                
                optimizer.zero_grad()
                (sub_seg_feats_1, sub_edge_index_1, sub_edge_attr_1, sub_edge_bias_1, mapping_to_origin_idx_1), \
                    (sub_seg_feats_2, sub_edge_index_2, sub_edge_attr_2, sub_edge_bias_2, mapping_to_origin_idx_2), \
                        sub_seg_ids, sub_cellids, time_bin_tensor = batch

                sub_seg_feats_1 = self.feat_emb(sub_seg_feats_1)
                sub_seg_feats_2 = self.feat_emb(sub_seg_feats_2)

                model_rtn = self.model(sub_seg_feats_1, sub_edge_index_1, sub_edge_attr_1, sub_edge_bias_1, mapping_to_origin_idx_1, time_bin_tensor, \
                                        sub_seg_feats_2, sub_edge_index_2, sub_edge_attr_2, sub_edge_bias_2, mapping_to_origin_idx_2, time_bin_tensor, \
                                        sub_cellids, sub_seg_ids)
                loss_moco = self.model.loss_mtl(*model_rtn,
                                            Config.sarn_moco_loss_local_weight,
                                            Config.sarn_moco_loss_temporal_weight,
                                            Config.sarn_moco_loss_global_weight)

                recon_embed = self.model.encoder_q(sub_seg_feats_1, sub_edge_index_1, sub_edge_attr_1, sub_edge_bias_1, time_bin_tensor)
                recon_embed = recon_embed[mapping_to_origin_idx_1]
                loss_sem = self._semantic_reconstruction_loss(recon_embed, sub_seg_ids)
                loss_flow = self._flow_reconstruction_loss(recon_embed, sub_seg_ids)

                total_loss = loss_moco + Config.sarn_semantic_loss_weight * loss_sem + Config.sarn_flow_loss_weight * loss_flow

                total_loss.backward()
                # gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) +
                    list(self.feat_emb.parameters()) +
                    list(self.semantic_head.parameters()) +
                    list(self.flow_head.parameters()),
                    max_norm=1.0)
                optimizer.step()
                loss_ep.append(total_loss.item())
                train_gpu.append(tool_funcs.GPUInfo.mem()[0])
                train_ram.append(tool_funcs.RAMInfo.mem())

                if i_batch % 50 == 0:
                    logging.debug("[Training] ep-batch={}-{}, loss={:.3f}, @={:.3f}, gpu={}, ram={}" \
                        .format(i_ep, i_batch, total_loss.item(), time.time() - _time_batch, \
                            tool_funcs.GPUInfo.mem(), tool_funcs.RAMInfo.mem()))


            loss_ep_avg = tool_funcs.mean(loss_ep)
            logging.info("[Training] ep={}: avg_loss={:.3f}, @={:.3f}, gpu={}, ram={}" \
                    .format(i_ep, loss_ep_avg, time.time() - _time_ep, tool_funcs.GPUInfo.mem(), tool_funcs.RAMInfo.mem()))
            
            training_gpu_usage = tool_funcs.mean(train_gpu)
            training_ram_usage = tool_funcs.mean(train_ram)

            # early stopping
            if loss_ep_avg < best_loss_train:
                best_epoch = i_ep
                best_loss_train = loss_ep_avg
                bad_counter = 0
                torch.save({'model_state_dict': self.model.state_dict(),
                            'feat_emb_state_dict': self.feat_emb.state_dict(),
                            'semantic_head_state_dict': self.semantic_head.state_dict(),
                            'flow_head_state_dict': self.flow_head.state_dict()},
                            self.checkpoint_path)
            else:
                bad_counter += 1

            if bad_counter == bad_patience or (i_ep + 1) == Config.sarn_epochs:
                logging.info("[Training] END! best_epoch={}, best_loss_train={:.6f}" \
                            .format(best_epoch, best_loss_train))
                break
        
        return {'enc_train_time': time.time()-training_starttime, \
                'enc_train_gpu': training_gpu_usage, \
                'enc_train_ram': training_ram_usage}


    def test(self):
        pass


    def finetune_forward(self, sub_seg_idxs, is_training: bool):
        eval_time_bin = self._resolve_time_bin(self.as_eval_time_bin)
        time_bins = torch.full((len(sub_seg_idxs),), eval_time_bin, dtype=torch.long, device=Config.device)
        if is_training:
            self.feat_emb.train()
            self.model.train()
            embs = self.model.encoder_q(self.feat_emb(self.seg_feats), self.t_edge_index, self.t_edge_attr, self.t_edge_as_bias, time_bins)[sub_seg_idxs]

        else:
            with torch.no_grad():
                self.feat_emb.eval()
                self.model.eval()
                embs = self.model.encoder_q(self.feat_emb(self.seg_feats), self.t_edge_index, self.t_edge_attr, self.t_edge_as_bias, time_bins)[sub_seg_idxs]
        return embs


    def __train_data_generator_batchi(self, edge_index_1: EdgeIndex, \
                                            edge_index_2: typing.Union[EdgeIndex, None], \
                                            shuffle = True):
        cur_index = 0
        n_segs = len(self.seg_idx_to_id)
        seg_idxs = list(range(n_segs))

        if shuffle: # for training
            random.shuffle(seg_idxs)

        while cur_index < n_segs:
            end_index = cur_index + Config.sarn_batch_size \
                            if cur_index + Config.sarn_batch_size < n_segs \
                            else n_segs
            sub_seg_idx = seg_idxs[cur_index: end_index]
            time_bin = self._sample_time_bin()
            time_bin_tensor = torch.full((len(sub_seg_idx),), time_bin, dtype=torch.long, device=Config.device)

            sub_edge_index_1, new_x_idx_1, mapping_to_origin_idx_1, sub_edge_attr_1, sub_edge_ids_1 = \
                                edge_index_1.sub_edge_index(sub_seg_idx)
            sub_seg_feats_1 = self.seg_feats[new_x_idx_1]
            sub_edge_index_1 = torch.tensor(sub_edge_index_1, dtype = torch.long, device = Config.device)
            sub_edge_attr_1 = torch.tensor(sub_edge_attr_1, dtype = torch.float32, device = Config.device)
            sub_edge_bias_1 = self._build_as_bias_tensor(edge_index_1, sub_edge_ids_1, time_bin)
            
            if edge_index_2 != None:
                sub_edge_index_2, new_x_idx_2, mapping_to_origin_idx_2, sub_edge_attr_2, sub_edge_ids_2 = \
                                    edge_index_2.sub_edge_index(sub_seg_idx)
                sub_seg_feats_2 = self.seg_feats[new_x_idx_2]
                sub_edge_index_2 = torch.tensor(sub_edge_index_2, dtype = torch.long, device = Config.device)
                sub_edge_attr_2 = torch.tensor(sub_edge_attr_2, dtype = torch.float32, device = Config.device)
                sub_edge_bias_2 = self._build_as_bias_tensor(edge_index_2, sub_edge_ids_2, time_bin)

                sub_seg_ids = [self.seg_idx_to_id[idx] for idx in sub_seg_idx]
                sub_cellids = [self.seg_idx_to_cellid[idx] for idx in sub_seg_idx]
                sub_seg_ids = torch.tensor(sub_seg_ids, dtype = torch.long, device = Config.device)
                sub_cellids = torch.tensor(sub_cellids, dtype = torch.long, device = Config.device)
                
                yield (sub_seg_feats_1, sub_edge_index_1, sub_edge_attr_1, sub_edge_bias_1, mapping_to_origin_idx_1), \
                    (sub_seg_feats_2, sub_edge_index_2, sub_edge_attr_2, sub_edge_bias_2, mapping_to_origin_idx_2), \
                                sub_seg_ids, sub_cellids, time_bin_tensor
            else:
                yield sub_seg_feats_1, sub_edge_index_1, sub_edge_attr_1, sub_edge_bias_1, mapping_to_origin_idx_1, time_bin_tensor

            cur_index = end_index
    

    @torch.no_grad()
    def load_model_state(self, f_path):
        checkpoint = torch.load(f_path)
        self.feat_emb.load_state_dict(checkpoint['feat_emb_state_dict'])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        if 'semantic_head_state_dict' in checkpoint:
            self.semantic_head.load_state_dict(checkpoint['semantic_head_state_dict'])
        if 'flow_head_state_dict' in checkpoint:
            self.flow_head.load_state_dict(checkpoint['flow_head_state_dict'])
        self.feat_emb.to(Config.device)
        self.model.to(Config.device)
        self.semantic_head.to(Config.device)
        self.flow_head.to(Config.device)


    @torch.no_grad()
    def get_embeddings(self, from_checkpoint): # return embs on cpu!
        if from_checkpoint:
            self.load_model_state(self.checkpoint_path)

        edge_index_1 = copy.deepcopy(self.osm_data.edge_index)
        # build edge_attr tensor for full graph
        full_edge_attr = torch.tensor(edge_index_1.eattr, dtype = torch.float32, device = Config.device)

        self.feat_emb.eval()
        self.model.eval()
        self.semantic_head.eval()
        self.flow_head.eval()
        embs = torch.empty((0), device = Config.device)

        with torch.no_grad():
            for i_batch, batch in enumerate(self.__train_data_generator_batchi(edge_index_1, None, shuffle = False)):
                    
                sub_seg_feats_1, sub_edge_index_1, sub_edge_attr_1, sub_edge_bias_1, mapping_to_origin_idx_1, time_bin_tensor = batch
                sub_seg_feats_1 = self.feat_emb(sub_seg_feats_1)

                emb = self.model.encoder_q(sub_seg_feats_1, sub_edge_index_1, sub_edge_attr_1, sub_edge_bias_1, time_bin_tensor)
                emb = emb[mapping_to_origin_idx_1]
                embs = torch.cat((embs, emb), 0)

            embs = F.normalize(embs, dim = 1) # dim=0 feature norm, dim=1 obj norm
            return embs
        return None


    @torch.no_grad()
    def dump_embeddings(self, embs = None):
        if embs == None:
            embs = self.get_embeddings(True)
        with open(self.embs_path, 'wb') as fh:
            pickle.dump(embs, fh, protocol = pickle.HIGHEST_PROTOCOL)
        logging.info('[dump embedding] done.')
        return

    def _semantic_reconstruction_loss(self, embeddings, seg_ids):
        if embeddings is None or embeddings.size(0) == 0:
            return torch.tensor(0.0, device=Config.device)
        num_cls = self.osm_data.count_highway_cls
        preds = self.semantic_head(embeddings)
        cls_logits = preds[:, :num_cls]
        lanes_pred = preds[:, num_cls:num_cls + 1].squeeze(-1)
        one_logits = preds[:, num_cls + 1:num_cls + 2].squeeze(-1)
        rad_pred = preds[:, num_cls + 2:].squeeze(-1)

        cls_target, lanes_target, one_target, rad_target = self._gather_semantic_targets(seg_ids)
        if cls_target is None:
            return torch.tensor(0.0, device=Config.device)

        loss = F.cross_entropy(cls_logits, cls_target)
        loss = loss + F.mse_loss(lanes_pred, lanes_target)
        loss = loss + F.binary_cross_entropy_with_logits(one_logits, one_target)
        loss = loss + F.smooth_l1_loss(rad_pred, rad_target)
        return loss

    def _flow_reconstruction_loss(self, embeddings, seg_ids):
        if embeddings is None or embeddings.size(0) == 0:
            return torch.tensor(0.0, device=Config.device)
        preds = self.flow_head(embeddings)
        speed_pred, visit_pred, cong_pred = preds.split(1, dim=1)
        speed_pred = speed_pred.squeeze(-1)
        visit_pred = visit_pred.squeeze(-1)
        cong_pred = cong_pred.squeeze(-1)

        speed_target, visit_target, cong_target = self._gather_flow_targets(seg_ids)
        if speed_target is None:
            return torch.tensor(0.0, device=Config.device)

        loss = F.mse_loss(speed_pred, speed_target)
        loss = loss + F.mse_loss(visit_pred, visit_target)
        loss = loss + F.mse_loss(cong_pred, cong_target)
        return loss

    def _gather_semantic_targets(self, seg_ids):
        if seg_ids is None or seg_ids.numel() == 0:
            return (None, None, None, None)
        seg_list = seg_ids.detach().cpu().tolist()
        lookup = self.osm_data.segment_semantic_lookup
        rows = lookup.reindex(seg_list).fillna(0)
        cls = torch.tensor(rows['highway_cls'].astype(int).values, dtype=torch.long, device=Config.device)
        lanes = torch.tensor(rows['lanes'].astype(float).values, dtype=torch.float32, device=Config.device)
        one_way = torch.tensor(rows['one_way_flag'].astype(float).values, dtype=torch.float32, device=Config.device)
        radian = torch.tensor(rows['radian'].astype(float).values, dtype=torch.float32, device=Config.device)
        return cls, lanes, one_way, radian

    def _gather_flow_targets(self, seg_ids):
        if seg_ids is None or seg_ids.numel() == 0:
            return (None, None, None)
        seg_list = seg_ids.detach().cpu().tolist()
        stats = getattr(self.osm_data, 'edge_temporal_stats', {}) or {}
        speeds, visits, congs = [], [], []
        for seg in seg_list:
            seg_stats = stats.get(seg, {}) or {}
            speeds.append(self._mean_stat_value(seg_stats.get('avg_speed_bin')))
            visits.append(self._mean_stat_value(seg_stats.get('visit_count_bin')))
            congs.append(self._mean_stat_value(seg_stats.get('congestion_bin')))
        speed_tensor = torch.tensor(speeds, dtype=torch.float32, device=Config.device)
        visit_tensor = torch.tensor(visits, dtype=torch.float32, device=Config.device)
        cong_tensor = torch.tensor(congs, dtype=torch.float32, device=Config.device)
        return speed_tensor, visit_tensor, cong_tensor

    @staticmethod
    def _mean_stat_value(value):
        if value is None:
            return 0.0
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return 0.0
            return float(np.mean(value))
        if isinstance(value, np.ndarray):
            return float(value.mean()) if value.size > 0 else 0.0
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _build_as_bias_tensor(self, edge_index_obj: EdgeIndex, edge_ids, time_bin):
        if (not self.as_enabled) or edge_index_obj.as_geo is None:
            return None
        if edge_ids is None:
            return None
        edge_ids = np.asarray(edge_ids, dtype=np.int64)
        if edge_ids.size == 0:
            return None
        alpha = Config.sarn_as_alpha
        beta = Config.sarn_as_beta
        gamma = Config.sarn_as_gamma
        bias = alpha * edge_index_obj.as_geo[edge_ids] + beta * edge_index_obj.as_sem[edge_ids]
        if gamma > 0 and edge_index_obj.as_flow is not None and edge_index_obj.as_flow.size > 0:
            tb = self._resolve_time_bin(time_bin)
            bias = bias + gamma * edge_index_obj.as_flow[tb, edge_ids]
        bias = np.clip(bias, 0.0, 1.0)
        return torch.tensor(bias, dtype=torch.float32, device=Config.device)

    def _build_full_as_bias(self, edge_index_obj: EdgeIndex, time_bin):
        if edge_index_obj.length() == 0:
            return None
        all_ids = np.arange(edge_index_obj.length(), dtype=np.int64)
        return self._build_as_bias_tensor(edge_index_obj, all_ids, time_bin)

    def _resolve_time_bin(self, time_bin=None):
        if self.as_num_bins <= 0:
            return 0
        if time_bin is None:
            return random.randrange(self.as_num_bins)
        time_bin = int(time_bin)
        time_bin = max(0, min(time_bin, self.as_num_bins - 1))
        return time_bin

    def _sample_time_bin(self):
        return self._resolve_time_bin(None)


def graph_aug_edgeindex(edge_index: EdgeIndex):
    # 1. sample to-be-removed edges by weights respectively
    # 2. union all these to-be-removed edges in one set

    _time = time.time()
    n_ori_edges = edge_index.length()
    n_topo_remove = n_spatial_remove = 0

    edges_topo_weight = edge_index.tweight # shallow copy
    edges_topo_weight_0 = (edges_topo_weight == 0) # to mask
    n_topo = n_ori_edges - sum(edges_topo_weight_0)

    max_tweight = max(edges_topo_weight) + 1.5
    edges_topo_weight = np.log(max_tweight - edges_topo_weight) / np.log(1.5)
    edges_topo_weight[edges_topo_weight_0] = 0
    sum_tweight = sum(edges_topo_weight)
    edges_topo_weight = edges_topo_weight / sum_tweight
    edges_topo_weight = edges_topo_weight.tolist()

    edges_idxs_to_remove = set(np.random.choice(n_ori_edges, p = edges_topo_weight, \
                                                size = int(Config.sarn_break_edge_topo_prob * n_topo), \
                                                replace = False))
    n_topo_remove = len(edges_idxs_to_remove)

    edges_idxs_to_remove = list(edges_idxs_to_remove)
    edge_index.remove_edges(edges_idxs_to_remove)

    logging.debug("[Graph Augment] @={:.0f}, #original_edges={}, #edges_broken={} ({}+{}), #edges_left={}" \
                    .format(time.time() - _time, n_ori_edges, len(edges_idxs_to_remove), \
                            n_topo_remove, n_spatial_remove, edge_index.length() ))

    return edge_index



