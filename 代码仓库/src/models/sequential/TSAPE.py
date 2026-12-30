# -*- coding: UTF-8 -*-
""" TSAPE (SASRec backbone)
Reference:
    "Temporal-Series-Aware Adaptive Positional Encoding for Transformer-based Sequential Recommendation"
    Qi et al., WWW'2026.  Official (RecBole) code: https://github.com/rongbo-qi/TSAPE_Rec
Notes:
    The sequence of time intervals is encoded (LSTM -> Conv1d residual -> SE channel attention -> MLP)
    into one vector per position, which is added to item + position embeddings.

    --max_time           : tau_max in Eq.(4), set above the 95th percentile of the intervals in each dataset.
    --use_request_time 1 : as in the paper (Sec. 4.1) and official code, position i gets t_{i+1}-t_i, so the last
                           position uses the timestamp of the interaction being predicted (the "present" time).
    --use_request_time 0 : strict setting, position i gets t_i-t_{i-1}; only historical timestamps are used.
    --time_scale log     : log(1+dt)/log(1+max_time) instead of the official linear dt/max_time (our variant).
CMD example:
    python main.py --model_name TSAPE --emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 \
    --history_max 20 --dataset Grocery_and_Gourmet_Food
"""

import numpy as np
import torch
import torch.nn as nn

from models.BaseModel import SequentialModel
from utils import layers


class SEBlock(nn.Module):
    """ Channel attention: squeeze over the sequence, then re-weight the hidden channels """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(channels, max(channels // reduction, 1))
        self.fc2 = nn.Linear(max(channels // reduction, 1), channels)

    def forward(self, x):  # [B, L, H]
        w = self.fc2(self.fc1(x.mean(dim=1)).relu()).sigmoid()
        return x * w[:, None, :]


class IntervalEncoder(nn.Module):
    def __init__(self, hidden, max_time, time_scale='linear', rnn_layers=3, use_cnn=1, use_se=1,
                 encoder_init='official'):
        super().__init__()
        self.max_time, self.time_scale = max_time, time_scale
        self.encoder_init = encoder_init
        self.use_cnn, self.use_se = use_cnn, use_se
        self.rnn = nn.LSTM(1, hidden, num_layers=rnn_layers, batch_first=True)
        if use_cnn:
            self.cnn = nn.Sequential(
                nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
                nn.Conv1d(hidden, hidden, 5, padding=2))
        if use_se:
            self.se = SEBlock(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden, eps=1e-12)
        self.reset_parameters()

    def reset_parameters(self):
        # Same as the official code: std=0.02, zero bias, eps=1e-12. ReChorus' default init (random bias) together
        # with eps=1e-5 drowns the tiny signal that survives the small-weight MLP, and the encoder then collapses
        # to a constant vector that ignores the intervals.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self.encoder_init == 'official':
                    nn.init.normal_(m.weight, mean=0.0, std=0.02)
                else:  # our variant: variance-preserving, so the time signal is not shrunk layer by layer
                    nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, dt):  # [B, L], seconds
        dt = dt.clamp(0, self.max_time)
        if self.time_scale == 'log':
            x = torch.log1p(dt) / np.log1p(self.max_time)
        else:
            x = dt / self.max_time
        h, _ = self.rnn(x.unsqueeze(-1))
        if self.use_cnn:
            h = h + self.cnn(h.transpose(1, 2)).transpose(1, 2)
        if self.use_se:
            h = self.se(h)
        return self.norm(self.mlp(h))


class TSAPE(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'max_time', 'time_scale',
                      'use_request_time', 'use_interval', 'use_pos', 'use_cnn', 'use_se', 'use_proj', 'encoder_init']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64, help='Size of embedding vectors.')
        parser.add_argument('--num_layers', type=int, default=1, help='Number of self-attention layers.')
        parser.add_argument('--num_heads', type=int, default=4, help='Number of attention heads.')
        parser.add_argument('--max_time', type=float, default=1e8, help='Interval upper bound (seconds).')
        parser.add_argument('--time_scale', type=str, default='linear', help='linear (official) or log.')
        parser.add_argument('--use_request_time', type=int, default=1, help='See the notes above.')
        parser.add_argument('--use_interval', type=int, default=1, help='0: remove the interval encoder.')
        parser.add_argument('--use_pos', type=int, default=1,
                            help='1/0: keep/drop the original position embedding (alpha in Eq.(10)); '
                                 '2: learn the balance between the two encodings with a gate (our variant).')
        parser.add_argument('--use_cnn', type=int, default=1, help='0: remove convolutions.')
        parser.add_argument('--use_se', type=int, default=1, help='0: remove channel attention.')
        parser.add_argument('--encoder_init', type=str, default='official', help='official (std=0.02) or xavier.')
        parser.add_argument('--use_proj', type=int, default=1,
                            help='1: linear layer after the Transformer (official code, not in the paper); 0: remove.')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.max_his = args.history_max
        self.use_request_time = args.use_request_time
        self.use_interval = args.use_interval
        self.use_pos = args.use_pos
        self.use_proj = args.use_proj

        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)
        self.input_norm = nn.LayerNorm(self.emb_size, eps=1e-12)
        self.input_dropout = nn.Dropout(self.dropout)
        if self.use_interval:
            self.interval_encoder = IntervalEncoder(
                self.emb_size, args.max_time, args.time_scale, use_cnn=args.use_cnn, use_se=args.use_se,
                encoder_init=args.encoder_init)
        self.transformer_block = nn.ModuleList([
            layers.TransformerLayer(d_model=self.emb_size, d_ff=self.emb_size, n_heads=args.num_heads,
                                    dropout=self.dropout, kq_same=False)
            for _ in range(args.num_layers)])
        if self.use_proj:
            self.output_projection = nn.Linear(self.emb_size, self.emb_size)
        self.apply(self.init_weights)
        if self.use_interval:
            self.interval_encoder.reset_parameters()
        if self.use_pos == 2:
            # Adaptive fusion: g = 2 * sigmoid(W[PE_original; PE_time] + b), weights g and 2 - g. With W = b = 0 both
            # weights are 1, so training starts exactly from the plain sum used when use_pos = 1.
            assert self.use_interval, 'use_pos=2 needs the interval encoder'
            self.fusion_gate = nn.Linear(2 * self.emb_size, self.emb_size)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.zeros_(self.fusion_gate.bias)

    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']            # [B, n_candidates]
        history = feed_dict['history_items']    # [B, L]
        lengths = feed_dict['lengths']          # [B]
        batch_size, seq_len = history.shape

        valid = (history > 0).long()
        idx = torch.arange(seq_len, device=history.device)
        position = (lengths[:, None] - idx[None, :]) * valid
        x = self.i_embeddings(history)
        pe_time = self.interval_encoder(feed_dict['intervals'].float()) if self.use_interval else None
        if self.use_pos == 2:
            pe_pos = self.p_embeddings(position)
            gate = 2 * torch.sigmoid(self.fusion_gate(torch.cat([pe_pos, pe_time], dim=-1)))
            x, pe_time = x + gate * pe_pos, (2 - gate) * pe_time
        elif self.use_pos:
            x = x + self.p_embeddings(position)
        x = self.input_dropout(self.input_norm(x))
        if self.use_interval:
            x = x + pe_time

        mask = torch.tril(torch.ones(1, 1, seq_len, seq_len, dtype=torch.long, device=history.device))
        for block in self.transformer_block:
            x = block(x, mask)
        if self.use_proj:
            x = self.output_projection(x)
        his_vector = x[torch.arange(batch_size, device=history.device), lengths - 1, :]
        prediction = (his_vector[:, None, :] * self.i_embeddings(i_ids)).sum(-1)
        return {'prediction': prediction.view(batch_size, -1)}

    def customize_parameters(self):
        # No weight decay on the interval encoder (the official configs do not set any, RecBole's default is 0).
        # Its gradients are tiny, so with ReChorus' Adam + L2 the decay term dominates and drives the weights to 0.
        encoder = [p for n, p in self.named_parameters() if n.startswith(('interval_encoder.', 'fusion_gate.'))]
        ids = {id(p) for p in encoder}
        groups = [{**g, 'params': [p for p in g['params'] if id(p) not in ids]}
                  for g in super().customize_parameters()]
        return groups + ([{'params': encoder, 'weight_decay': 0}] if encoder else [])

    class Dataset(SequentialModel.Dataset):
        def _get_feed_dict(self, index):
            feed_dict = super()._get_feed_dict(index)
            t = feed_dict['history_times']
            if self.model.use_request_time:
                feed_dict['intervals'] = np.diff(np.append(t, self.data['time'][index]))
            else:
                feed_dict['intervals'] = np.diff(t, prepend=t[0])
            return feed_dict
