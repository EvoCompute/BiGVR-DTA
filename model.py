import dgl
import dgl.nn.pytorch as dglnn
import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Cross-graph interaction without explicit distance edges
#    Teacher's suggestion: keep intra-graph edges, but let the
#    protein-ligand interaction be learned by attention.
# ============================================================

class BidirectionalCrossAttention(nn.Module):
    """
    Dense bidirectional cross-attention inside each complex.

    No residue-atom interaction edges are required. Ligand atoms attend
    to residues, and residues attend to ligand atoms. The returned tensors
    are used as the "external" messages in the existing GRU-style fusion.
    """

    def __init__(self, ligand_dim, residue_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.ligand_from_residue = nn.MultiheadAttention(
            embed_dim=ligand_dim,
            num_heads=num_heads,
            kdim=residue_dim,
            vdim=residue_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.residue_from_ligand = nn.MultiheadAttention(
            embed_dim=residue_dim,
            num_heads=num_heads,
            kdim=ligand_dim,
            vdim=ligand_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.ligand_norm = nn.LayerNorm(ligand_dim)
        self.residue_norm = nn.LayerNorm(residue_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ligand_feat, residue_feat, ligand_counts, residue_counts):
        device = ligand_feat.device
        lig_counts = ligand_counts.tolist()
        res_counts = residue_counts.tolist()
        B = len(lig_counts)
        max_lig = max(lig_counts)
        max_res = max(res_counts)

        # Pad variable-length sequences so the whole batch runs in one kernel call.
        lig_padded = ligand_feat.new_zeros(B, max_lig, ligand_feat.shape[-1])
        res_padded = residue_feat.new_zeros(B, max_res, residue_feat.shape[-1])
        # True = position is padding (ignored by MHA)
        lig_key_mask = torch.ones(B, max_lig, dtype=torch.bool, device=device)
        res_key_mask = torch.ones(B, max_res, dtype=torch.bool, device=device)

        lig_start = res_start = 0
        for i, (lc, rc) in enumerate(zip(lig_counts, res_counts)):
            lig_padded[i, :lc] = ligand_feat[lig_start:lig_start + lc]
            res_padded[i, :rc] = residue_feat[res_start:res_start + rc]
            lig_key_mask[i, :lc] = False
            res_key_mask[i, :rc] = False
            lig_start += lc
            res_start += rc

        # Single batched attention call instead of B sequential calls.
        lig_msg, _ = self.ligand_from_residue(
            lig_padded, res_padded, res_padded,
            key_padding_mask=res_key_mask, need_weights=False,
        )
        res_msg, _ = self.residue_from_ligand(
            res_padded, lig_padded, lig_padded,
            key_padding_mask=lig_key_mask, need_weights=False,
        )

        # Write results back into pre-allocated contiguous tensors.
        lig_out = ligand_feat.new_empty(ligand_feat.shape)
        res_out = residue_feat.new_empty(residue_feat.shape)
        lig_start = res_start = 0
        for i, (lc, rc) in enumerate(zip(lig_counts, res_counts)):
            lig_out[lig_start:lig_start + lc] = self.ligand_norm(self.dropout(lig_msg[i, :lc]))
            res_out[res_start:res_start + rc] = self.residue_norm(self.dropout(res_msg[i, :rc]))
            lig_start += lc
            res_start += rc

        return lig_out, res_out


# ============================================================
# 2. Message fusion: GRU-style vector gate
#
#    Difference from model.py GatedHeterogeneousAggregator:
#      model.py : scalar gate in (0,1) from cat([m_int, m_ext])
#                 → one number per node, symmetric input
#      Here     : vector gate (d-dim) from m_ext alone
#                 → per-dimension interaction strength,
#                   gate driven only by the cross-graph signal
#
#    Binding site hook:
#      last_gate_residue [N_res, d] encodes how strongly each
#      residue dimension is updated by ligand interaction.
#      g.mean(-1) is a natural per-residue binding site score.
#      When adding the BS task, attach a classification head here.
# ============================================================

class GRUFuseAggregator(nn.Module):

    def __init__(self, ligand_dim, residue_dim):
        super().__init__()

        # Ligand branch
        self.lig_W_int  = nn.Linear(ligand_dim, ligand_dim)
        self.lig_W_ext  = nn.Linear(ligand_dim, ligand_dim)
        self.lig_W_gate = nn.Linear(ligand_dim, ligand_dim)
        self.lig_norm   = nn.LayerNorm(ligand_dim)

        # Residue branch
        self.res_W_int  = nn.Linear(residue_dim, residue_dim)
        self.res_W_ext  = nn.Linear(residue_dim, residue_dim)
        self.res_W_gate = nn.Linear(residue_dim, residue_dim)
        self.res_norm   = nn.LayerNorm(residue_dim)

        # Binding site hook — set during forward, gradient preserved.
        # Shape: [N_residue, residue_dim] after each forward pass.
        self.last_gate_residue = None

    def forward(self, tensors, dsttype):
        feats = [t[0] if isinstance(t, tuple) else t for t in tensors]

        if len(feats) == 0:
            return None
        if len(feats) == 1:
            return feats[0]

        m_int, m_ext = feats[0], feats[1]

        if dsttype == 'ligand_atom':
            g      = torch.sigmoid(self.lig_W_gate(m_ext))
            h_int  = torch.tanh(self.lig_W_int(m_int))
            h_ext  = torch.tanh(self.lig_W_ext(m_ext))
            return self.lig_norm((1 - g) * h_int + g * h_ext)

        if dsttype == 'residue':
            g      = torch.sigmoid(self.res_W_gate(m_ext))
            h_int  = torch.tanh(self.res_W_int(m_int))
            h_ext  = torch.tanh(self.res_W_ext(m_ext))
            self.last_gate_residue = g          # keep grad for BS task
            return self.res_norm((1 - g) * h_int + g * h_ext)

        return None


# ============================================================
# 3. Internal edge conv wrapper (GatedGCNConv)
# ============================================================

class GatedGCNConvWrapper(nn.Module):

    def __init__(self, input_feats, edge_feats, output_feats, dropout=0.1, batch_norm=True):
        super().__init__()
        self.gated_conv = dglnn.GatedGCNConv(
            input_feats=input_feats,
            edge_feats=edge_feats,
            output_feats=output_feats,
            dropout=dropout,
            batch_norm=batch_norm,
            residual=True
        )
        self.edge_back_proj = None
        if edge_feats != output_feats:
            self.edge_back_proj = nn.Linear(output_feats, edge_feats)

    def forward(self, g, feat, edge_feat=None):
        if isinstance(g, tuple):
            actual_graph = g[0]
            actual_feat  = g[1] if len(g) > 1 else feat
        else:
            actual_graph = g
            actual_feat  = feat

        if isinstance(actual_feat, tuple):
            actual_feat = actual_feat[0]

        if edge_feat is None:
            raise ValueError("GatedGCNConv requires edge features!")

        node_feat, updated_edge_feat = self.gated_conv(actual_graph, actual_feat, edge_feat)

        if self.edge_back_proj is not None:
            updated_edge_feat = self.edge_back_proj(updated_edge_feat)

        return node_feat, updated_edge_feat


# ============================================================
# 4. Heterogeneous graph conv with edge feature update
# ============================================================

class HeteroGraphConvWithEdge(nn.Module):

    def __init__(self, mods, aggregate):
        super().__init__()
        self.mods = nn.ModuleDict(mods)
        self.aggregate_fn = aggregate

    def forward(self, g, inputs, mod_kwargs=None):
        if mod_kwargs is None:
            mod_kwargs = {}

        dst_msgs = {ntype: [] for ntype in g.ntypes}
        updated_edge_feats = {}

        for stype, etype, dtype in g.canonical_etypes:
            if etype not in self.mods:
                continue
            rel_graph = g[stype, etype, dtype]
            if rel_graph.num_edges() == 0:
                continue

            mod  = self.mods[etype]
            feat = inputs[stype] if stype == dtype else (inputs[stype], inputs[dtype])
            result = mod(rel_graph, feat, **mod_kwargs.get(etype, {}))

            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], torch.Tensor):
                node_feat, edge_feat = result
                updated_edge_feats[etype] = edge_feat
            else:
                node_feat = result

            dst_msgs[dtype].append(node_feat)

        rsts = {}
        for ntype, msgs in dst_msgs.items():
            if not msgs:
                continue
            agg = self.aggregate_fn(msgs, ntype)
            if agg is not None:
                rsts[ntype] = agg

        if updated_edge_feats:
            return rsts, updated_edge_feats
        return rsts


# ============================================================
# 5. Sequence + SMILES branch for DTA-only fusion
# ============================================================

class SequenceSmilesBranch(nn.Module):
    """DeepDTA-style protein sequence + SMILES feature encoder."""

    def __init__(self, num_filters=32, embed_dim=128, dropout=0.1):
        super().__init__()
        self.smi_embed = nn.Embedding(num_embeddings=65, embedding_dim=embed_dim, padding_idx=0)
        self.seq_embed = nn.Embedding(num_embeddings=26, embedding_dim=embed_dim, padding_idx=0)

        self.smi_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, num_filters, kernel_size=4),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters, kernel_size=4),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters, kernel_size=4),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.seq_cnn = nn.Sequential(
            nn.Conv1d(embed_dim, num_filters, kernel_size=8),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters, kernel_size=8),
            nn.ReLU(),
            nn.Conv1d(num_filters, num_filters, kernel_size=8),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.out_dim = num_filters * 2
        self.dropout = nn.Dropout(dropout)

    def forward(self, smi_tokens, seq_tokens):
        smi_h = self.smi_embed(smi_tokens).permute(0, 2, 1)
        seq_h = self.seq_embed(seq_tokens).permute(0, 2, 1)
        smi_h = self.smi_cnn(smi_h).squeeze(-1)
        seq_h = self.seq_cnn(seq_h).squeeze(-1)
        return self.dropout(torch.cat([smi_h, seq_h], dim=-1))


# ============================================================
# 6. Main model: HGCNDTAV2
# ============================================================

class HGCNDTAV2(nn.Module):

    def __init__(self,
                 in_feat_ligand=108,
                 in_feat_residue=128,
                 ligand_edge_dim=23,
                 residue_edge_dim=429,
                 cross_num_heads=4,
                 cross_dropout=0.1,
                 bs_pool_alpha=0.3,
                 cross_attention_layers="all",
                 use_seq_smi_branch=False,
                 seq_smi_beta=0.2,
                 seq_smi_fusion="residual"):
        super().__init__()

        self.ligand_edge_dim  = ligand_edge_dim
        self.residue_edge_dim = residue_edge_dim
        if cross_attention_layers not in {"all", "third_only"}:
            raise ValueError("cross_attention_layers must be 'all' or 'third_only'.")
        self.cross_attention_layers = cross_attention_layers
        self.use_seq_smi_branch = bool(use_seq_smi_branch)
        self.seq_smi_beta = float(seq_smi_beta)
        if seq_smi_fusion not in {"residual", "weighted"}:
            raise ValueError("seq_smi_fusion must be 'residual' or 'weighted'.")
        self.seq_smi_fusion = seq_smi_fusion

        # BatchNorm after each conv layer
        self.ligand_bn1  = nn.BatchNorm1d(108)
        self.ligand_bn2  = nn.BatchNorm1d(216)
        self.ligand_bn3  = nn.BatchNorm1d(432)
        self.residue_bn1 = nn.BatchNorm1d(128)
        self.residue_bn2 = nn.BatchNorm1d(216)
        self.residue_bn3 = nn.BatchNorm1d(432)

        # GRU-style vector gate aggregators
        self.aggregator1 = GRUFuseAggregator(ligand_dim=108,  residue_dim=128)
        self.aggregator2 = GRUFuseAggregator(ligand_dim=216,  residue_dim=216)
        self.aggregator3 = GRUFuseAggregator(ligand_dim=432,  residue_dim=432)

        self.cross_attn1 = BidirectionalCrossAttention(
            ligand_dim=108, residue_dim=128,
            num_heads=cross_num_heads, dropout=cross_dropout
        )
        self.cross_attn2 = BidirectionalCrossAttention(
            ligand_dim=216, residue_dim=216,
            num_heads=cross_num_heads, dropout=cross_dropout
        )
        self.cross_attn3 = BidirectionalCrossAttention(
            ligand_dim=432, residue_dim=432,
            num_heads=cross_num_heads, dropout=cross_dropout
        )

        # Keep the unused modules in the state dict for checkpoint compatibility,
        # but exclude them from optimization in the layer-3-only ablation.
        if self.cross_attention_layers == "third_only":
            for module in (
                self.cross_attn1, self.cross_attn2,
                self.aggregator1, self.aggregator2,
            ):
                module.requires_grad_(False)

        # ===== Layer 1: 108/128 → 108/128 =====
        self.hconv01 = HeteroGraphConvWithEdge({
            'bond':           GatedGCNConvWrapper(108, ligand_edge_dim,  108),
            'r_r_interation': GatedGCNConvWrapper(128, residue_edge_dim, 128),
        }, aggregate=self.aggregator1)

        # ===== Layer 2: 108/128 → 216/216 =====
        self.hconv02 = HeteroGraphConvWithEdge({
            'bond':           GatedGCNConvWrapper(108, ligand_edge_dim,  216),
            'r_r_interation': GatedGCNConvWrapper(128, residue_edge_dim, 216),
        }, aggregate=self.aggregator2)

        # ===== Layer 3: 216/216 → 432/432 =====
        self.hconv03 = HeteroGraphConvWithEdge({
            'bond':           GatedGCNConvWrapper(216, ligand_edge_dim,  432),
            'r_r_interation': GatedGCNConvWrapper(216, residue_edge_dim, 432),
        }, aggregate=self.aggregator3)

        self.seq_smi_branch = SequenceSmilesBranch() if self.use_seq_smi_branch else None

        # DTA prediction head. When enabled, sequence/SMILES features are fused
        # before fc01 instead of fusing scalar predictions at the end.
        dta_input_dim = 432 * 2
        if self.seq_smi_branch is not None:
            dta_input_dim += self.seq_smi_branch.out_dim
        self.fc01 = nn.Linear(dta_input_dim, 1024)
        self.fc02 = nn.Linear(1024, 512)
        self.fc03 = nn.Linear(512, 1)

        # Binding site prediction head:
        # combine residue context and interaction gate for richer BS cues.
        self.bs_head = nn.Sequential(
            nn.Linear(432 * 2, 256),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(256, 1),
        )

        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(p=0.1)
        # Residual mixing between original max pooling and BS-guided pooling.
        # Keep alpha conservative to avoid hurting in-domain performance.
        self.bs_pool_alpha = float(bs_pool_alpha)

    def forward(self, graph, feat, seq_tokens=None, smi_tokens=None, seq_smi_mask=None):
        g = graph
        h = feat

        ligand_edge_feat  = g.edges['bond'].data['feat']
        residue_edge_feat = g.edges['r_r_interation'].data['feat']

        try:
            ligand_counts = g.batch_num_nodes('ligand_atom')
            residue_counts = g.batch_num_nodes('residue')
        except Exception:
            device = h['ligand_atom'].device
            ligand_counts = torch.tensor([g.num_nodes('ligand_atom')], device=device)
            residue_counts = torch.tensor([g.num_nodes('residue')], device=device)

        def _run_conv(conv, cross_attn, aggregator, h, lef, ref, use_cross_attention=True):
            result = conv(g, h, mod_kwargs={
                'bond':           {'edge_feat': lef},
                'r_r_interation': {'edge_feat': ref},
            })
            if isinstance(result, tuple):
                intra_h, ef = result
                lef = ef.get('bond', lef)
                ref = ef.get('r_r_interation', ref)
            else:
                intra_h = result

            if not use_cross_attention:
                return intra_h, lef, ref

            lig_cross, res_cross = cross_attn(
                intra_h['ligand_atom'],
                intra_h['residue'],
                ligand_counts,
                residue_counts,
            )
            fused_h = {
                'ligand_atom': aggregator([intra_h['ligand_atom'], lig_cross], 'ligand_atom'),
                'residue': aggregator([intra_h['residue'], res_cross], 'residue'),
            }
            return fused_h, lef, ref

        # Layer 1
        h, ligand_edge_feat, residue_edge_feat = _run_conv(
            self.hconv01, self.cross_attn1, self.aggregator1, h,
            ligand_edge_feat, residue_edge_feat,
            use_cross_attention=self.cross_attention_layers == "all")
        if 'ligand_atom' in h and h['ligand_atom'] is not None:
            h['ligand_atom'] = self.relu(self.ligand_bn1(h['ligand_atom']))
        if 'residue' in h and h['residue'] is not None:
            h['residue'] = self.relu(self.residue_bn1(h['residue']))

        # Layer 2
        h, ligand_edge_feat, residue_edge_feat = _run_conv(
            self.hconv02, self.cross_attn2, self.aggregator2, h,
            ligand_edge_feat, residue_edge_feat,
            use_cross_attention=self.cross_attention_layers == "all")
        if 'ligand_atom' in h and h['ligand_atom'] is not None:
            h['ligand_atom'] = self.relu(self.ligand_bn2(h['ligand_atom']))
        if 'residue' in h and h['residue'] is not None:
            h['residue'] = self.relu(self.residue_bn2(h['residue']))

        # Layer 3
        h, ligand_edge_feat, residue_edge_feat = _run_conv(
            self.hconv03, self.cross_attn3, self.aggregator3, h, ligand_edge_feat, residue_edge_feat)
        if 'ligand_atom' in h and h['ligand_atom'] is not None:
            h['ligand_atom'] = self.relu(self.ligand_bn3(h['ligand_atom']))
        if 'residue' in h and h['residue'] is not None:
            h['residue'] = self.relu(self.residue_bn3(h['residue']))

        g.nodes['ligand_atom'].data['feat'] = h['ligand_atom']
        g.nodes['residue'].data['feat']     = h['residue']

        # BS logits first (node-level), then use BS probability to guide residue readout.
        bs_input = torch.cat([h['residue'], self.aggregator3.last_gate_residue], dim=-1)
        bs_logits = self.bs_head(bs_input).squeeze(-1)
        bs_prob = torch.sigmoid(bs_logits).unsqueeze(-1)  # [N_res, 1]
        g.nodes['residue'].data['bs_prob'] = bs_prob

        # Original max readout (stable backbone).
        ligand_node_feat = dgl.readout_nodes(g, 'feat', op='max', ntype='ligand_atom')
        residue_max_feat = dgl.readout_nodes(g, 'feat', op='max', ntype='residue')

        # BS-guided weighted mean readout for residues.
        residue_weighted_sum = dgl.readout_nodes(
            g, 'feat', weight='bs_prob', op='sum', ntype='residue'
        )
        residue_weight_sum = dgl.readout_nodes(
            g, 'bs_prob', op='sum', ntype='residue'
        ).clamp(min=1e-6)
        residue_bs_feat = residue_weighted_sum / residue_weight_sum

        # Residual mix to reduce regression risk on 2016/2013.
        alpha = self.bs_pool_alpha
        residue_node_feat = (1.0 - alpha) * residue_max_feat + alpha * residue_bs_feat

        combined = torch.cat([ligand_node_feat, residue_node_feat], dim=1)

        if self.seq_smi_branch is not None:
            if seq_tokens is None or smi_tokens is None:
                raise ValueError("Sequence/SMILES branch is enabled, but seq/smi tokens were not provided.")
            seq_smi_feat = self.seq_smi_branch(smi_tokens, seq_tokens)
            if seq_smi_mask is None:
                seq_smi_mask = torch.ones(seq_smi_feat.size(0), 1, device=seq_smi_feat.device, dtype=seq_smi_feat.dtype)
            else:
                seq_smi_mask = seq_smi_mask.to(seq_smi_feat.device, dtype=seq_smi_feat.dtype).view(-1, 1)
            combined = torch.cat([combined, seq_smi_feat * seq_smi_mask], dim=1)

        out = self.dropout(self.relu(self.fc01(combined)))
        out = self.dropout(self.relu(self.fc02(out)))
        dta_pred = self.fc03(out)

        return dta_pred, bs_logits


# ============================================================
# 7. Binding site prediction interface (for future use)
#
#    After a forward pass, aggregator3.last_gate_residue holds
#    [N_residue, 432] — the per-residue interaction gate from layer 3.
#
#    To add binding site prediction:
#      1. Add a classification head (Linear 432→1) on last_gate_residue
#      2. Generate labels: residues within 5Å of any ligand atom → 1
#      3. Loss: BCEWithLogitsLoss with pos_weight for class imbalance
#      4. Total loss = affinity_loss + lambda * bs_loss
# ============================================================

def get_bs_scores(model):
    """
    Per-residue binding site scores from the layer-3 interaction gate.
    Returns [N_residue] tensor in (0, 1). Use after model.forward().
    """
    g = model.aggregator3.last_gate_residue
    if g is None:
        return None
    return g.mean(dim=-1)
