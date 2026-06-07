"""
ManiDF Ablation Study (Ablation: without Weight Distortion Aggregation)

Ablation study: Keep Stage 1 Distortion Embedding, but replace Stage 3 weight_distortion aggregation with simple mean pooling.

Sequence-level input format (B, L, D).

Architecture Flow:
1. Distortion-aware Embedding: 
   - Compute distortion (missing_rate + time_delta) and embed into features
   
2. Spatio-Temporal Encoder (Sequence-level):
   - Feature refinement layer
   - Transformer for temporal modeling
   - GNN for inter-variable modeling

3. Series-level Aggregation with Simple Mean Pooling (ABLATION):
   - Simple mean pooling instead of weight_distortion weighted aggregation
   - Weighted aggregation to get variable-level representations

4. Post-aggregation Variable Relationship Modeling:
   - GNN on aggregated variable features for cross-variable dependencies
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.embed import TimeEmbedding, ValueEmbedding

# ==========================================
# Basic Building Blocks
# ==========================================

class nconv(nn.Module):
    """Normalized graph convolution operation"""
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        # x: (B, F, N, M)
        # A: (B, M, N, N)
        x = torch.einsum('bfnm,bmnv->bfvm', (x, A))
        return x.contiguous()


class linear(nn.Module):
    """Linear layer using 1x1 convolution"""
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


class gcn(nn.Module):
    """Graph Convolutional Network layer"""
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super(gcn, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        # x: (B, F, N, M)
        # support: list of adjacency matrices (B, M, N, N)
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        return F.relu(h)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (Batch, Seq_len, D_model)
        x = x + self.pe[:, :x.size(1), :]
        return x


# ==========================================
# Distortion-aware Embedding (KEPT)
# ==========================================

class DistortionAwareEmbedding(nn.Module):
    """Embedding layer that incorporates distortion information"""
    def __init__(self, d_model, device=None, dropout=0.1, use_te=True):
        super().__init__()
        self.d_model = d_model
        self.time_embedding = TimeEmbedding(d_model=d_model).to(device)
        self.value_embedding = ValueEmbedding(c_in=2, d_model=d_model).to(device)
        self.distortion_embedding = nn.Linear(1, d_model)
        self.use_te = use_te
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, tt, x, x_mark, distortion):
        """
        Args:
            tt: time values [B, L, D]
            x: observed values [B, L, D]
            x_mark: observation mask [B, L, D]
            distortion: distortion values [B, L, 1]
        Returns:
            embedded features [B*D, L, d_model]
        """
        B, L, D = x.shape
        
        # Time embedding
        time_emb = self.time_embedding(tt.unsqueeze(dim=-1))  # [B, L, D, d_model]
        
        # Value embedding
        x_int = torch.cat([x.unsqueeze(dim=-1), x_mark.unsqueeze(dim=-1)], dim=-1)
        value_emb = self.value_embedding(x_int)  # [B, L, D, d_model]
        
        # Combine time and value embeddings
        if self.use_te:
            x_emb = x_mark.unsqueeze(dim=-1) * time_emb + value_emb
        else:
            x_emb = value_emb
        
        # Add distortion embedding
        dist_emb = self.distortion_embedding(distortion)  # [B, L, d_model]
        dist_emb = dist_emb.unsqueeze(2).expand_as(x_emb)  # [B, L, D, d_model]
        x_emb = x_emb + dist_emb
        
        # Reshape: [B, L, D, d_model] -> [B*D, L, d_model]
        x_emb = x_emb.permute(0, 2, 1, 3).reshape(B * D, L, self.d_model)
        
        return self.dropout(x_emb)


# ==========================================
# Main Model
# ==========================================

class ManiDF_wo_Var(nn.Module):
    """
    ManiDF (Ablation: without Weight Distortion Aggregation).
    
    Compatible with sequence-level input format (B, L, D).
    
    Architecture:
    1. Distortion Embedding: distortion (missing_rate + time_delta) → embedding (KEPT)
    2. Spatio-Temporal Encoder: Feature Refinement + Transformer + GNN
    3. Series-level Aggregation: Simple mean pooling (ABLATION: no weight_distortion)
    4. Variable Relationship: GNN on aggregated variable features
    
    Args:
        args: Configuration object containing model hyperparameters
    """
    
    def __init__(self, args):
        super(ManiDF_wo_Var, self).__init__()
        
        # Basic configuration
        self.device = args.device
        self.d_model = args.hid_dim
        self.N = args.ndim  # number of variables
        self.n_layer = args.nlayer
        self.batch_size = None
        
        # Distortion parameters (kept for Stage 1 distortion embedding)
        self.alpha = getattr(args, 'dist_alpha', 1.0)
        self.beta = getattr(args, 'dist_beta', 1.0)
        # ABLATION: gamma and delta are no longer used since weight_distortion is removed
        self.gamma = nn.Parameter(torch.tensor(0.5), requires_grad=True)
        self.delta = nn.Parameter(torch.tensor(0.5), requires_grad=True)
        self.density_window = int(getattr(args, 'density_window', 10))
        self.eps = 1e-6
        
        # ==========================================
        # Stage 1: Distortion-aware Embedding (KEPT)
        # ==========================================
        
        self.enc_embedding = DistortionAwareEmbedding(
            d_model=self.d_model,
            device=self.device,
            dropout=args.dropout,
            use_te=True
        )
        
        # ==========================================
        # Stage 2: Spatio-Temporal Encoder
        # ==========================================
        
        # Feature refinement
        self.feature_refine = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(inplace=True)
        )
        
        # Transformer for temporal modeling
        self.ADD_PE = PositionalEncoding(self.d_model)
        self.transformer_encoder = nn.ModuleList()
        for _ in range(self.n_layer):
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.d_model, 
                nhead=args.nhead, 
                batch_first=True
            )
            self.transformer_encoder.append(
                nn.TransformerEncoder(encoder_layer, num_layers=args.tf_layer)
            )
        
        # GNN for inter-variable modeling
        nodevec_dim = args.node_dim
        self.nodevec_dim = nodevec_dim
        self.supports_len = 1
        
        self.nodevec1 = nn.Parameter(torch.randn(self.N, nodevec_dim).to(self.device), requires_grad=True)
        self.nodevec2 = nn.Parameter(torch.randn(nodevec_dim, self.N).to(self.device), requires_grad=True)
        
        self.nodevec_linear1 = nn.ModuleList()
        self.nodevec_linear2 = nn.ModuleList()
        self.nodevec_gate1 = nn.ModuleList()
        self.nodevec_gate2 = nn.ModuleList()
        self.gconv = nn.ModuleList()
        
        for _ in range(self.n_layer):
            self.nodevec_linear1.append(nn.Linear(self.d_model, nodevec_dim))
            self.nodevec_linear2.append(nn.Linear(self.d_model, nodevec_dim))
            self.nodevec_gate1.append(nn.Sequential(
                nn.Linear(self.d_model + nodevec_dim, 1),
                nn.Tanh(),
                nn.ReLU()
            ))
            self.nodevec_gate2.append(nn.Sequential(
                nn.Linear(self.d_model + nodevec_dim, 1),
                nn.Tanh(),
                nn.ReLU()
            ))
            self.gconv.append(gcn(self.d_model, self.d_model, args.dropout, 
                                  support_len=self.supports_len, order=args.hop))
        
        # ==========================================
        # Stage 4: Post-aggregation Variable Relationship GNN
        # ==========================================
        
        self.var_nodevec1 = nn.Parameter(torch.randn(self.N, nodevec_dim).to(self.device), requires_grad=True)
        self.var_nodevec2 = nn.Parameter(torch.randn(nodevec_dim, self.N).to(self.device), requires_grad=True)
        
        self.var_nodevec_linear1 = nn.Linear(self.d_model, nodevec_dim)
        self.var_nodevec_linear2 = nn.Linear(self.d_model, nodevec_dim)
        self.var_nodevec_gate1 = nn.Sequential(
            nn.Linear(self.d_model + nodevec_dim, 1),
            nn.Tanh(),
            nn.ReLU()
        )
        self.var_nodevec_gate2 = nn.Sequential(
            nn.Linear(self.d_model + nodevec_dim, 1),
            nn.Tanh(),
            nn.ReLU()
        )
        
        self.var_gconv = gcn(self.d_model, self.d_model, args.dropout, support_len=1, order=args.hop)
        self.var_ln = nn.LayerNorm(self.d_model)
        
        # ==========================================
        # Decoder
        # ==========================================
        
        self.predict_decoder = nn.Sequential(
            nn.Linear(self.d_model + 1, self.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(inplace=True),
            nn.Linear(self.d_model, 1),
        ).to(self.device)
        
        # Auxiliary loss placeholder
    
    # ==========================================
    # Distortion Computation Methods
    # (Only _compute_distortion is kept for Stage 1)
    # ==========================================
    
    def _compute_distortion(self, tt, mask):
        """
        Compute distortion based on missing rate and time intervals.
        
        Args:
            tt: time values (B, L, D)
            mask: observation mask (B, L, D)
        
        Returns:
            distortion: (B, L, 1) distortion values in [0, 1]
        """
        B, L, D = mask.shape
        
        if L == 0:
            return torch.zeros((B, 0, 1), device=mask.device)
        
        # 1. Missing rate component
        missing_rate = 1.0 - (mask.sum(dim=-1, keepdim=True) / (D + self.eps))
        
        # 2. Time delta component
        if tt.dim() == 2:
            time_scalar = tt.unsqueeze(dim=-1)
        else:
            denom = mask.sum(dim=-1, keepdim=True) + self.eps
            time_scalar = (tt * mask).sum(dim=-1, keepdim=True) / denom
        
        delta = torch.zeros_like(time_scalar)
        if L > 1:
            delta[:, 1:, :] = torch.abs(time_scalar[:, 1:, :] - time_scalar[:, :-1, :])
            max_delta = delta.max(dim=1, keepdim=True).values + self.eps
        else:
            max_delta = torch.ones_like(delta[:, :1, :]) + self.eps
        delta_norm = delta / max_delta
        
        distortion = self.alpha * missing_rate + self.beta * delta_norm
        return torch.clamp(distortion, min=0.0, max=1.0)
    
    # ==========================================
    # Backbone Methods (Sequence-level)
    # ==========================================
    
    def run_backbone(self, x_emb):
        """
        Stage 2: Spatio-Temporal Encoder for sequence-level data.
        
        Args:
            x_emb: embedded features [B*D, L, d_model]
        
        Returns:
            processed features [B*D, L, d_model]
        """
        BD, L, FeatDim = x_emb.shape
        B = BD // self.N
        
        # Reshape to [B, N, L, F]
        x = x_emb.view(B, self.N, L, FeatDim)
        
        # 1. Feature refinement
        x = self.feature_refine(x)
        
        # 2. Transformer + GNN layers
        for layer in range(self.n_layer):
            if layer > 0:
                x_last = x.clone()
            
            # Temporal: Transformer
            x_temporal = x.view(B * self.N, L, FeatDim)
            x_temporal = self.ADD_PE(x_temporal)
            x_temporal = self.transformer_encoder[layer](x_temporal)
            x = x_temporal.view(B, self.N, L, FeatDim)
            
            # Spatial: GNN (treat L as M dimension)
            nodevec1 = self.nodevec1.view(1, 1, self.N, self.nodevec_dim).repeat(B, L, 1, 1)
            nodevec2 = self.nodevec2.view(1, 1, self.nodevec_dim, self.N).repeat(B, L, 1, 1)
            
            x_perm = x.permute(0, 2, 1, 3)  # [B, L, N, F]
            
            x_gate1 = self.nodevec_gate1[layer](torch.cat([x_perm, nodevec1], dim=-1))
            x_gate2 = self.nodevec_gate2[layer](torch.cat([x_perm, nodevec2.permute(0, 1, 3, 2)], dim=-1))
            
            x_p1 = x_gate1 * self.nodevec_linear1[layer](x_perm)
            x_p2 = x_gate2 * self.nodevec_linear2[layer](x_perm)
            
            nodevec1 = nodevec1 + x_p1
            nodevec2 = nodevec2 + x_p2.permute(0, 1, 3, 2)
            
            adp = F.softmax(F.relu(torch.matmul(nodevec1, nodevec2)), dim=-1)
            supports = [adp]
            
            # GNN forward: [B, N, L, F] -> [B, F, N, L]
            x_gcn_in = x.permute(0, 3, 1, 2)
            x_gcn_out = self.gconv[layer](x_gcn_in, supports)
            x = x_gcn_out.permute(0, 2, 3, 1)
            
            if layer > 0:
                x = x + x_last
        
        # Reshape back to [B*N, L, F]
        x_out = x.reshape(B * self.N, L, FeatDim)
        return x_out
    
    def series_level_aggregation(self, seq_out, mask):
        """
        Stage 3: Series-level Aggregation using Simple Mean Pooling (ABLATION).
        
        ABLATION: Replaced weight_distortion weighted aggregation with simple mean pooling.
        
        Args:
            seq_out: backbone output [B*D, L, d_model]
            mask: observation mask [B, L, D]
        
        Returns:
            variable-level features [B, D, d_model]
        """
        B = mask.shape[0]
        D = self.N
        L = mask.shape[1]
        
        # ABLATION: Simple mean pooling based only on mask
        # Original code used weight_distortion:
        # w_time = (1.0 - weight_distortion).permute(0, 2, 1).reshape(B * D, L)
        # weights = w_time * mask_var
        
        # New code: Simple mask-based mean pooling
        mask_var = mask.permute(0, 2, 1).reshape(B * D, L)  # [B*D, L]
        
        # Normalize weights (uniform weights for observed points)
        weight_sum = mask_var.sum(dim=1, keepdim=True)
        weights = mask_var / (weight_sum + self.eps)  # [B*D, L]
        
        # Mean pooling aggregation
        agg_feat = torch.sum(seq_out * weights.unsqueeze(-1), dim=1)  # [B*D, d_model]
        var_feat = agg_feat.view(B, D, -1)  # [B, D, d_model]
        
        return var_feat
    
    def variable_relationship_modeling(self, var_feat):
        """
        Stage 4: Post-aggregation Variable Relationship Modeling.
        
        Args:
            var_feat: variable-level features [B, D, d_model]
        
        Returns:
            enhanced features [B, D, d_model]
        """
        B, D, _ = var_feat.shape
        
        # Build adaptive graph
        n1 = self.var_nodevec1.view(1, 1, self.N, self.nodevec_dim).repeat(B, 1, 1, 1)
        n2 = self.var_nodevec2.view(1, 1, self.nodevec_dim, self.N).repeat(B, 1, 1, 1)
        
        x_perm = var_feat.unsqueeze(1)  # [B, 1, D, F]
        
        g1 = self.var_nodevec_gate1(torch.cat([x_perm, n1], dim=-1))
        g2 = self.var_nodevec_gate2(torch.cat([x_perm, n2.permute(0, 1, 3, 2)], dim=-1))
        
        p1 = g1 * self.var_nodevec_linear1(x_perm)
        p2 = g2 * self.var_nodevec_linear2(x_perm)
        
        n1 = n1 + p1
        n2 = n2 + p2.permute(0, 1, 3, 2)
        
        adp = F.softmax(F.relu(torch.matmul(n1, n2)), dim=-1)
        
        # GCN: [B, F, N, 1]
        x_post = var_feat.permute(0, 2, 1).unsqueeze(-1)
        x_gcn_out = self.var_gconv(x_post, [adp])
        
        var_feat_out = x_gcn_out.squeeze(-1).permute(0, 2, 1)
        var_feat_out = self.var_ln(var_feat_out)
        
        return var_feat_out
    
    def forecasting(self, time_steps_to_predict, observed_data, observed_tp, observed_mask):
        """
        Perform forecasting with the full pipeline.
        
        Interface:
        
        Args:
            time_steps_to_predict: prediction time points (B, L_pred) or (B, L_pred, D)
            observed_data: observed values (B, L, D)
            observed_tp: observation times (B, L, D) or (B, L)
            observed_mask: observation mask (B, L, D)
        
        Returns:
            predictions (1, B, L_pred, D)
        """
        B, L, D = observed_data.shape
        self.batch_size = B
        
        # Handle time format
        if observed_tp.dim() == 2:
            observed_tp = observed_tp.unsqueeze(dim=-1).repeat(1, 1, D)
        
        if L == 0:
            if time_steps_to_predict.dim() == 2:
                Lp = time_steps_to_predict.size(1)
            else:
                Lp = time_steps_to_predict.size(1)
            return torch.zeros((1, B, Lp, D), device=observed_data.device)
        
        # ==========================================
        # Stage 1: Distortion-aware Embedding (KEPT)
        # ==========================================
        
        distortion = self._compute_distortion(observed_tp, observed_mask)
        emb = self.enc_embedding(observed_tp, observed_data, observed_mask, distortion)
        # emb: [B*D, L, d_model]
        
        # ==========================================
        # Stage 2: Spatio-Temporal Encoder
        # ==========================================
        
        seq_out = self.run_backbone(emb)  # [B*D, L, d_model]
        
        # ==========================================
        # Stage 3: Series-level Aggregation with Simple Mean Pooling (ABLATION)
        # ==========================================
        
        # ABLATION: No longer compute weight_distortion
        # Original code:
        # weight_distortion = self._compute_weight_distortion(observed_tp, observed_mask)
        # var_feat = self.series_level_aggregation(seq_out, weight_distortion, observed_mask)
        
        # New code: Simple mean pooling
        var_feat = self.series_level_aggregation(seq_out, observed_mask)
        # var_feat: [B, D, d_model]
        
        # ==========================================
        # Stage 4: Variable Relationship Modeling
        # ==========================================
        
        var_feat = self.variable_relationship_modeling(var_feat)  # [B, D, d_model]
        
        # ==========================================
        # Stage 5: Decoding
        # ==========================================
        
        if time_steps_to_predict.dim() == 2:
            time_pred = time_steps_to_predict.unsqueeze(dim=-1).repeat(1, 1, D)
        else:
            time_pred = time_steps_to_predict
        
        B, Lp, _ = time_pred.shape
        time_pred = time_pred.unsqueeze(dim=-1)  # [B, Lp, D, 1]
        
        h = var_feat.unsqueeze(dim=1).repeat(1, Lp, 1, 1)  # [B, Lp, D, d_model]
        h = torch.cat([h, time_pred], dim=-1)  # [B, Lp, D, d_model+1]
        
        output = self.predict_decoder(h).unsqueeze(dim=0).squeeze(dim=-1)
        # output: [1, B, Lp, D]
        
        return output