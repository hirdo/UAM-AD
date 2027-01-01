import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """Single Graph Attention Network layer.

    Computes attention-weighted aggregation of neighbor features following
    the TraceDAE Structure Autoencoder formulation (equations 3-6).
    """

    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2):
        super(GATLayer, self).__init__()
        self.W = nn.Linear(in_features, out_features, bias=False)
        # Decomposed attention: a([h_i || h_j]) = a_l·h_i + a_r·h_j
        # Avoids materialising [B, N, N, 2D] — same expressivity, fewer FLOPs.
        self.a_l = nn.Linear(out_features, 1, bias=False)
        self.a_r = nn.Linear(out_features, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)
        self._eye = None  # lazy-cached identity matrix

    def forward(self, x, adj):
        """
        Args:
            x:   [B, N, in_features]  node feature matrix
            adj: [B, N, N]            adjacency matrix (binary or weighted)
        Returns:
            h_out: [B, N, out_features]
        """
        h = self.W(x)                          # [B, N, D]
        B, N, D = h.shape

        # Decomposed attention scoring: O(B·N·D) instead of O(B·N²·2D)
        e_l = self.a_l(h)                      # [B, N, 1]
        e_r = self.a_r(h)                      # [B, N, 1]
        e = self.leakyrelu(e_l + e_r.transpose(1, 2))  # [B, N, N] via broadcast

        # Lazy-cache eye to avoid repeated allocation every forward call
        if self._eye is None or self._eye.shape[0] != N or self._eye.device != adj.device:
            self._eye = torch.eye(N, device=adj.device)
        adj_self = (adj + self._eye.unsqueeze(0)) > 0
        e = e.masked_fill(~adj_self, float('-inf'))

        alpha = F.softmax(e, dim=-1)           # [B, N, N]
        alpha = torch.nan_to_num(alpha, nan=0.0)
        alpha = self.dropout(alpha)

        h_out = torch.bmm(alpha, h)            # [B, N, out_features]
        return F.elu(h_out)


class TraceEncoder(nn.Module):
    """GAT-based Structure Autoencoder encoder (TraceDAE, Section IV-C-1).

    Encodes a Service Trace Graph (STG) into node embeddings ZV via:
      1. Linear projection: Z'V = ReLU(X * Wx + bx)
      2. Two GAT layers for structural neighborhood aggregation
    """

    def __init__(self, device, **kwargs):
        super(TraceEncoder, self).__init__()
        self.trace_c = kwargs["trace_c"]
        self.hidden_size = kwargs["hidden_size"]
        dropout = kwargs.get("trace_dropout", 0.1)

        self.input_proj = nn.Linear(self.trace_c, self.hidden_size)
        self.gat1 = GATLayer(self.hidden_size, self.hidden_size, dropout=dropout)
        self.gat2 = GATLayer(self.hidden_size, self.hidden_size, dropout=dropout)

    def forward(self, x, adj):
        """
        Args:
            x:   [B, N, trace_c]   node feature matrix
            adj: [B, N, N]         adjacency matrix
        Returns:
            z: [B, N, hidden_size]  node embeddings ZV
        """
        z = F.relu(self.input_proj(x))  # Z'V
        z = self.gat1(z, adj)
        z = self.gat2(z, adj)
        return z


class GraphConvLayer(nn.Module):
    """Graph convolution of the MolGAN discriminator (De Cao & Kipf 2018, Eq. 5), one edge type.

    A neighbour counts in proportion to its cell of adj, so the rebuilt graph (cells in
    (0, 1)) sends a gradient back to the Trace Decoder; GATLayer uses adj only as a mask.
    """

    def __init__(self, in_features, out_features, dropout=0.1):
        super(GraphConvLayer, self).__init__()
        self.self_proj = nn.Linear(in_features, out_features)
        self.nbr_proj = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adj):
        nbr = torch.bmm(adj, self.nbr_proj(x)) / adj.shape[-1]
        return self.dropout(torch.tanh(self.self_proj(x) + nbr))


class TraceEncoder_low(nn.Module):
    """Lightweight graph encoder used in the Discriminator."""

    def __init__(self, device, **kwargs):
        super(TraceEncoder_low, self).__init__()
        dropout = kwargs.get("trace_dropout", 0.1)
        self.input_proj = nn.Linear(kwargs["trace_c"], kwargs["hidden_size"])
        self.conv = GraphConvLayer(kwargs["hidden_size"], kwargs["hidden_size"], dropout=dropout)

    def forward(self, x, adj):
        """
        Args:
            x:   [B, N, trace_c]
            adj: [B, N, N]
        Returns:
            z: [B, N, hidden_size]
        """
        z = F.relu(self.input_proj(x))
        z = self.conv(z, adj)
        return z


class TraceModel(nn.Module):
    """Structure + Attribute Autoencoder for trace data.

    Encoder: two-layer GAT → node embeddings ZV.
    Structural decoder:  A_hat = sigmoid(ZS * ZT^T), with ZV = [ZS, ZT]: the first half of a service's
                         embedding is its role as caller, the second half its role as callee (source/target
                         vectors, Salha et al. 2019, Sec. 2.6). TraceDAE's sigmoid(ZV * ZV^T) (equation 7)
                         gives i->j and j->i the same value.
    Attribute decoder:   X_hat = Linear(ZV) → reconstruct latency_dev and error_rate.

    Combined anomaly score (trace_dis):
        loss_struct  = BCE(A_hat, A)              — topology reconstruction
        loss_latency = MSE(X_hat[:,5], X[:,5])    — latency_dev (z-score) reconstruction
        loss_error   = BCE(X_hat[:,3], X[:,3])    — error_rate reconstruction
        trace_dis    = loss_struct
                     + lambda_lat * loss_latency
                     + lambda_err * loss_error

    Feature layout expected in x (col index):
        0  call_count
        1  avg_dur_ms
        2  max_dur_ms
        3  error_rate   ∈ [0,1]  ← attribute loss (BCE)
        4  root_rate
        5  latency_dev           ← attribute loss (MSE)
    """

    # Feature column indices (must match preprocessing TRACE_C layout)
    COL_ERROR_RATE  = 3
    COL_LATENCY_DEV = 5

    def __init__(self, device, **kwargs):
        super(TraceModel, self).__init__()
        self.encoder    = TraceEncoder(device, **kwargs)
        self.trace_c    = kwargs["trace_c"]
        hidden_size     = kwargs["hidden_size"]

        # Attribute decoder: Z [B,N,H] → X_hat [B,N,trace_c]
        self.feat_decoder = nn.Linear(hidden_size, self.trace_c)

        # Loss weights for attribute reconstruction terms
        self.lambda_lat = kwargs.get("lambda_lat", 0.5)
        self.lambda_err = kwargs.get("lambda_err", 0.5)

    def forward(self, x, adj):
        """
        Args:
            x:   [B, N, trace_c]
            adj: [B, N, N]         binary adjacency (ground-truth structure), row = caller, column = callee
        Returns:
            z:           [B, N, hidden_size]  node embeddings
            adj_hat:     [B, N, N]            reconstructed adjacency
            loss:        [B]                  per-sample combined reconstruction loss
            feats_hat_slice: [B, N, 2]        reconstructed error_rate/latency_dev
            node_scores: [B, N]               per-node reconstruction score (RCA, TraceDAE Eq. 14)
        """
        z = self.encoder(x, adj)                                    # [B, N, H]

        # ── Structural decoder ────────────────────────────────────────────────
        # BCE is taken on the logits: same formula, but a cell whose sigmoid rounds to exactly 1.0 still gets a gradient
        z_src, z_dst = z.chunk(2, dim=-1)                           # [B, N, H/2] each
        adj_logits = torch.bmm(z_src, z_dst.transpose(1, 2))        # [B, N, N]
        adj_hat = torch.sigmoid(adj_logits)                         # [B, N, N]
        loss_struct_raw = F.binary_cross_entropy_with_logits(adj_logits, adj, reduction='none')  # [B, N, N]
        loss_struct = loss_struct_raw.mean(dim=[-2, -1])            # [B]
        # Per-node structural residual: row i = ‖A_i − Â_i‖ (TraceDAE Eq. 14 "A_i" term)
        loss_struct_per_node = loss_struct_raw.mean(dim=-1)         # [B, N]

        # ── Attribute decoder ─────────────────────────────────────────────────
        feats_hat = self.feat_decoder(z)                            # [B, N, trace_c]

        # latency_dev (col 5) — MSE: z-score can be negative, no sigmoid needed
        loss_latency_per_node = F.mse_loss(
            feats_hat[:, :, self.COL_LATENCY_DEV],
            x[:, :, self.COL_LATENCY_DEV],
            reduction='none',
        )                                                           # [B, N]
        loss_latency = loss_latency_per_node.mean(dim=-1)           # [B]

        # error_rate (col 3) — BCE: both in [0,1]
        loss_error_per_node = F.binary_cross_entropy_with_logits(
            feats_hat[:, :, self.COL_ERROR_RATE],
            x[:, :, self.COL_ERROR_RATE].clamp(0.0, 1.0),
            reduction='none',
        )                                                           # [B, N]
        loss_error = loss_error_per_node.mean(dim=-1)                # [B]

        # ── Combined trace_dis ────────────────────────────────────────────────
        loss = (loss_struct
                + self.lambda_lat * loss_latency
                + self.lambda_err * loss_error)

        # Per-node combined score (RCA): same weighting as `loss` above, but
        # keeping the node dimension instead of reducing it away.
        node_scores = (loss_struct_per_node
                       + self.lambda_lat * loss_latency_per_node
                       + self.lambda_err * loss_error_per_node)     # [B, N]

        # CHANGE 7: return feats_hat[:,:,[3,5]] for attribute discriminator
        # Only cols with explicit supervision (error_rate=3, latency_dev=5)
        feats_hat_slice = feats_hat[:, :, [self.COL_ERROR_RATE, self.COL_LATENCY_DEV]]  # [B, N, 2]

        return z, adj_hat, loss, feats_hat_slice, node_scores
