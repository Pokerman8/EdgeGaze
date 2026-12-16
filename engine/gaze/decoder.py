import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from ..core import register
from ..edgecrafter.box_ops import box_cxcywh_to_xyxy
from ..edgecrafter.decoder import ECTransformer, MLP, MSDeformableAttention
from ..edgecrafter.denoising import get_contrastive_denoising_training_group
from ..edgecrafter.segmentation_head import DepthwiseConvBlock, MLPBlock
from ..edgecrafter.utils import get_activation


class PersonConditioningAttention(nn.Module):
    def __init__(
        self,
        d_model,
        n_head,
        person_dim,
        num_roi_tokens,
        dropout=0.0,
    ):
        super().__init__()
        self.person_proj = (
            nn.Identity()
            if person_dim == d_model
            else nn.Linear(person_dim, d_model)
        )
        self.roi_position_embed = nn.Parameter(
            torch.empty(1, num_roi_tokens, d_model)
        )
        self.query_norm = nn.LayerNorm(d_model)
        self.person_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model,
            n_head,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.roi_position_embed, std=0.02)
        nn.init.zeros_(self.cross_attn.out_proj.weight)
        nn.init.zeros_(self.cross_attn.out_proj.bias)

    def forward(self, query, person_tokens):
        batch_size, num_queries, dim = query.shape
        query = query.flatten(0, 1).unsqueeze(1)
        person_tokens = self.person_proj(person_tokens)
        person_tokens = person_tokens + self.roi_position_embed
        person_tokens = person_tokens.flatten(0, 1)
        person_tokens = self.person_norm(person_tokens)

        attended, _ = self.cross_attn(
            self.query_norm(query),
            person_tokens,
            person_tokens,
            need_weights=False,
        )
        query = query + self.dropout(attended)
        return query.view(batch_size, num_queries, dim)


class GlobalGazeCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_head=8,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        use_person_conditioning=False,
        person_dim=256,
        person_num_tokens=9,
    ):
        super().__init__()
        self.person_attention = (
            PersonConditioningAttention(
                d_model,
                n_head,
                person_dim,
                person_num_tokens,
                dropout,
            )
            if use_person_conditioning
            else None
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_head, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, query, memory, person_tokens=None):
        if person_tokens is not None:
            query = self.person_attention(query, person_tokens)
        attn_output, _ = self.cross_attn(query, memory, memory)
        query = self.norm1(query + self.dropout1(attn_output))

        ffn_output = self.linear2(self.dropout2(self.activation(self.linear1(query))))
        query = self.norm2(query + self.dropout3(ffn_output))
        return query


class GlobalGazeDeformableCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_head=8,
        num_levels=3,
        num_points=4,
        dim_feedforward=1024,
        dropout=0.0,
        activation="relu",
        cross_attn_method="default",
        reference_box=(0.5, 0.5, 1.0, 1.0),
        use_self_attn=False,
        use_person_conditioning=False,
        person_dim=256,
        person_num_tokens=9,
    ):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_head={n_head}")

        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.person_attention = (
            PersonConditioningAttention(
                d_model,
                n_head,
                person_dim,
                person_num_tokens,
                dropout,
            )
            if use_person_conditioning
            else None
        )
        self.use_self_attn = use_self_attn
        if use_self_attn:
            self.self_attn = nn.MultiheadAttention(
                d_model,
                n_head,
                dropout=dropout,
                batch_first=True,
            )
            self.dropout_self = nn.Dropout(dropout)
            self.norm_self = nn.LayerNorm(d_model)

        self.cross_attn = MSDeformableAttention(
            d_model,
            n_head,
            num_levels,
            num_points,
            method=cross_attn_method,
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = get_activation(activation)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        reference_box = torch.tensor(reference_box, dtype=torch.float32)
        if reference_box.numel() != 4:
            raise ValueError("reference_box must contain [cx, cy, w, h]")
        self.register_buffer(
            "reference_box",
            reference_box.reshape(4),
            persistent=False,
        )

    def _build_multiscale_value(self, memory, spatial_shapes):
        bs, memory_len, dim = memory.shape
        if dim != self.n_head * self.head_dim:
            raise ValueError(
                f"memory dim={dim} does not match n_head*head_dim="
                f"{self.n_head * self.head_dim}"
            )

        level_sizes = [int(h) * int(w) for h, w in spatial_shapes]
        if memory_len != sum(level_sizes):
            raise ValueError(
                f"memory length={memory_len} does not match spatial_shapes total="
                f"{sum(level_sizes)}"
            )

        # The existing deformable core's default path expects per-level values
        # shaped as [B, heads, head_dim, H*W].
        value = memory.reshape(bs, memory_len, self.n_head, self.head_dim)
        value_levels = []
        start = 0
        for level_size in level_sizes:
            level = value[:, start : start + level_size]
            value_levels.append(level.permute(0, 2, 3, 1).contiguous())
            start += level_size
        return value_levels

    def _run_self_attn(self, query):
        if not self.use_self_attn:
            return query

        q = k = query
        query2, _ = self.self_attn(q, k, value=query)
        query = query + self.dropout_self(query2)
        return self.norm_self(query)

    def forward(self, query, memory, spatial_shapes, person_tokens=None):
        if person_tokens is not None:
            query = self.person_attention(query, person_tokens)
        query = self._run_self_attn(query)
        value = self._build_multiscale_value(memory, spatial_shapes)
        reference_points = self.reference_box.to(
            device=query.device,
            dtype=query.dtype,
        ).view(1, 1, 1, 4)
        reference_points = reference_points.expand(
            query.shape[0],
            query.shape[1],
            1,
            4,
        )

        attn_output = self.cross_attn(query, reference_points, value, spatial_shapes)
        query = self.norm1(query + self.dropout1(attn_output))

        ffn_output = self.linear2(self.dropout2(self.activation(self.linear1(query))))
        query = self.norm2(query + self.dropout3(ffn_output))
        return query


def unified_gaze_field_outputs(heatmap_logits):
    """Split unified 4097-way field logits into pixel probabilities and the
    outside log-odds, so sigmoid(log_odds) equals the field's P(outside)."""
    pixel_logits = heatmap_logits[..., :-1]
    outside_logit = heatmap_logits[..., -1:]
    pixel_probs = F.softmax(heatmap_logits, dim=-1)[..., :-1]
    outside_log_odds = outside_logit - torch.logsumexp(
        pixel_logits,
        dim=-1,
        keepdim=True,
    )
    return pixel_probs, outside_log_odds


class SingleScaleGazeDotProductHead(nn.Module):
    def __init__(self, gaze_heatmap_size=64):
        super().__init__()
        self.gaze_heatmap_size = gaze_heatmap_size

    def forward(self, query, memory, spatial_shapes):
        level_sizes = [
            int(height) * int(width) for height, width in spatial_shapes
        ]
        level_idx = max(range(len(level_sizes)), key=level_sizes.__getitem__)
        height, width = (int(value) for value in spatial_shapes[level_idx])
        start = sum(level_sizes[:level_idx])
        spatial_memory = memory[:, start : start + level_sizes[level_idx]]

        heatmap_logits = torch.matmul(
            query,
            spatial_memory.transpose(-2, -1),
        ) / math.sqrt(query.shape[-1])
        heatmap_logits = heatmap_logits.reshape(
            query.shape[0],
            query.shape[1],
            height,
            width,
        )
        if (height, width) != (self.gaze_heatmap_size, self.gaze_heatmap_size):
            heatmap_logits = (
                F.interpolate(
                    heatmap_logits.flatten(0, 1).unsqueeze(1),
                    size=(self.gaze_heatmap_size, self.gaze_heatmap_size),
                    mode="bilinear",
                    align_corners=False,
                )
                .squeeze(1)
                .reshape(query.shape[0], query.shape[1], -1)
            )
        else:
            heatmap_logits = heatmap_logits.flatten(-2)
        return heatmap_logits


class DenseGazeHeatmapHead(nn.Module):
    def __init__(
        self,
        hidden_dim,
        query_dims,
        gaze_heatmap_size=64,
    ):
        super().__init__()
        self.gaze_heatmap_size = gaze_heatmap_size
        self.spatial_blocks = nn.ModuleList(
            [DepthwiseConvBlock(hidden_dim) for _ in query_dims]
        )
        self.query_blocks = nn.ModuleList([MLPBlock(dim) for dim in query_dims])
        self.query_proj = nn.ModuleList(
            [
                nn.Identity() if dim == hidden_dim else nn.Linear(dim, hidden_dim)
                for dim in query_dims
            ]
        )
        self.bias = nn.Parameter(torch.zeros(len(query_dims)))

    def forward(self, spatial_features, query_features, layer_indices):
        spatial_features = F.interpolate(
            spatial_features,
            size=(self.gaze_heatmap_size, self.gaze_heatmap_size),
            mode="bilinear",
            align_corners=False,
        )

        heatmaps = []
        for query, layer_idx in zip(query_features, layer_indices):
            spatial = self.spatial_blocks[layer_idx](spatial_features)
            query = self.query_proj[layer_idx](
                self.query_blocks[layer_idx](query)
            )
            heatmaps.append(
                torch.einsum("bchw,bqc->bqhw", spatial, query)
                + self.bias[layer_idx]
            )

        return heatmaps


class SceneAttentionField(nn.Module):
    """Per-image pixel embedding P on the gaze-heatmap grid, shared by

    * a K-channel *field* head A that is densely supervised by training-time
      priors (saliency / object / head maps). By default A = conv1x1(P);
      field_source="encoder" instead predicts A directly from the encoder
      feature map, then resizes its logits to the gaze grid,
    * an optional *scene* term S = conv1x1(A) (K -> 1, zero-initialised) that is
      added to every person's heatmap logits, and
    * an optional per-person *interaction* term I_i = <W_l q_i, P(x)>.

    Nothing here consumes the priors at inference: A, S and I are all computed
    from the encoder's stride-8 feature map.
    """

    def __init__(
        self,
        hidden_dim,
        query_dims,
        num_channels=3,
        size=64,
        use_field=True,
        use_scene_term=False,
        use_interaction=False,
        detach_scene_term=False,
        use_outside_token=False,
        field_source="pixels",
    ):
        super().__init__()
        if field_source not in ("pixels", "encoder"):
            raise ValueError("field_source must be 'pixels' or 'encoder'")
        if field_source == "encoder" and not use_field:
            raise ValueError("field_source='encoder' requires use_field=True")
        if use_scene_term and not use_field:
            raise ValueError("the scene term is derived from the field head")
        if use_outside_token and not use_interaction:
            raise ValueError("the outside token reuses the interaction projection")
        self.size = size
        self.use_field = use_field
        self.use_scene_term = use_scene_term
        self.use_interaction = use_interaction
        self.detach_scene_term = detach_scene_term
        self.use_outside_token = use_outside_token
        self.field_source = field_source
        self.pixel_block = DepthwiseConvBlock(hidden_dim)
        if use_field:
            self.field_head = nn.Conv2d(hidden_dim, num_channels, kernel_size=1)
        if use_scene_term:
            self.scene_head = nn.Conv2d(num_channels, 1, kernel_size=1)
            # Start as an exact no-op so the fused model begins where the
            # un-fused one would.
            nn.init.zeros_(self.scene_head.weight)
            nn.init.zeros_(self.scene_head.bias)
        if use_interaction:
            self.query_blocks = nn.ModuleList([MLPBlock(dim) for dim in query_dims])
            self.query_proj = nn.ModuleList(
                [
                    nn.Identity() if dim == hidden_dim else nn.Linear(dim, hidden_dim)
                    for dim in query_dims
                ]
            )
            self.interaction_bias = nn.Parameter(torch.zeros(len(query_dims)))
        if use_outside_token:
            # One learnable "pixel embedding" per layer for the out-of-frame
            # bin: m_i = <W_l q_i, p_out> / sqrt(C), the same content-addressing
            # read-out the spatial bins use. Zero-initialised so the field
            # starts with P(out) = 1 / (|Omega| + 1).
            self.outside_tokens = nn.Parameter(
                torch.zeros(len(query_dims), hidden_dim)
            )
            self.outside_bias = nn.Parameter(torch.zeros(len(query_dims)))

    def forward(self, spatial_feat):
        pixels = F.interpolate(
            spatial_feat,
            size=(self.size, self.size),
            mode="bilinear",
            align_corners=False,
        )
        pixels = self.pixel_block(pixels)
        state = {"pixels": pixels}
        if self.use_field:
            if self.field_source == "encoder":
                # Auxiliary priors supervise the shared encoder output directly.
                # I_i still reads P from pixel_block; this loss bypasses that block.
                field = F.interpolate(
                    self.field_head(spatial_feat),
                    size=(self.size, self.size),
                    mode="bilinear",
                    align_corners=False,
                )
            else:
                field = self.field_head(pixels)
            state["field"] = field
            if self.use_scene_term:
                scene_input = field.detach() if self.detach_scene_term else field
                state["scene"] = self.scene_head(scene_input)
        return state

    def interaction(self, pixels, query, layer_idx, return_outside=False):
        """Per-person interaction logits I_i = <W_l q_i, P(x)> / sqrt(C).

        With ``return_outside=True`` the same projected query is also read
        against the layer's outside token, giving the out-of-frame logit
        ``m_i`` of shape [B, Q, 1]."""
        query = self.query_proj[layer_idx](self.query_blocks[layer_idx](query))
        scale = math.sqrt(pixels.shape[1])
        logits = torch.einsum("bchw,bqc->bqhw", pixels, query) / scale
        logits = logits + self.interaction_bias[layer_idx]
        if not return_outside:
            return logits
        if not self.use_outside_token:
            raise ValueError("use_outside_token=False: no outside token to read")
        outside = (query * self.outside_tokens[layer_idx]).sum(-1, keepdim=True)
        outside = outside / scale + self.outside_bias[layer_idx]
        return logits, outside


def _add_pixel_logits(heatmap_logits, extra):
    """Add [B, Q or 1, S*S] logits to heatmap logits that may carry a trailing
    'outside' bin (unified gaze field)."""
    num_pixels = extra.shape[-1]
    if heatmap_logits.shape[-1] == num_pixels:
        return heatmap_logits + extra
    return torch.cat(
        [heatmap_logits[..., :num_pixels] + extra, heatmap_logits[..., num_pixels:]],
        dim=-1,
    )


@register()
class EdgeGazeTransformer(ECTransformer):
    __share__ = ["num_classes", "eval_spatial_size"]

    def __init__(
        self,
        num_classes=80,
        hidden_dim=256,
        num_queries=300,
        feat_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32],
        num_levels=3,
        num_points=4,
        nhead=8,
        num_layers=6,
        dim_feedforward=1024,
        dropout=0.0,
        activation="silu",
        num_denoising=0,
        label_noise_ratio=0.5,
        box_noise_scale=1.0,
        learn_query_content=False,
        eval_spatial_size=None,
        eval_idx=-1,
        eps=1e-2,
        aux_loss=True,
        cross_attn_method="default",
        query_select_method="default",
        reg_max=32,
        reg_scale=4.0,
        layer_scale=1,
        share_bbox_head=False,
        share_score_head=False,
        mask_downsample_ratio=None,
        global_cross_attn_reference=False,
        gaze_heatmap_size=64,
        gaze_dim_feedforward=1024,
        gaze_dropout=0.0,
        gaze_cross_attn_type="vanilla",
        use_face_class_head=False,
        use_gaze_quality_head=False,
        detach_gaze_quality_head=False,
        gaze_deformable_reference_box=(0.5, 0.5, 1.0, 1.0),
        gaze_deformable_use_self_attn=False,
        use_dense_gaze_heatmap_head=False,
        use_unified_gaze_field=False,
        use_gaze_heatmap_residual_refinement=False,
        use_gaze_heatmap_residual_gating=False,
        gaze_heatmap_residual_gate_init=0.1,
        use_gaze_point_denoising=False,
        gaze_point_noise_scale=0.05,
        gaze_point_denoising_embed_scale=1.0,
        gaze_point_denoising_include_outside=True,
        use_predicted_bbox_gaze_condition=False,
        use_roi_head_gaze_condition=False,
        use_person_conditioned_gaze_attention=False,
        gaze_head_roi_size=3,
        return_encoder_proposal_outputs=False,
        encoder_only_detection=False,
        use_saf=False,
        saf_num_channels=3,
        saf_fuse=False,
        saf_detach_fuse=False,
        use_gaze_interaction=False,
        use_query_heatmap_head=True,
        saf_field_source="pixels",
    ):
        super().__init__(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            feat_channels=feat_channels,
            feat_strides=feat_strides,
            num_levels=num_levels,
            num_points=num_points,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            num_denoising=num_denoising,
            label_noise_ratio=label_noise_ratio,
            box_noise_scale=box_noise_scale,
            learn_query_content=learn_query_content,
            eval_spatial_size=eval_spatial_size,
            eval_idx=eval_idx,
            eps=eps,
            aux_loss=aux_loss,
            cross_attn_method=cross_attn_method,
            query_select_method=query_select_method,
            reg_max=reg_max,
            reg_scale=reg_scale,
            layer_scale=layer_scale,
            share_bbox_head=share_bbox_head,
            share_score_head=share_score_head,
            mask_downsample_ratio=mask_downsample_ratio,
            global_cross_attn_reference=global_cross_attn_reference,
        )
        self.gaze_heatmap_size = gaze_heatmap_size
        gaze_fusion_types = (
            "none",
            "vanilla",
            "global_deformable",
            "single_scale_dot_product",
        )
        if gaze_cross_attn_type not in gaze_fusion_types:
            raise ValueError(
                f"gaze_cross_attn_type must be one of {gaze_fusion_types}"
            )
        self.gaze_cross_attn_type = gaze_cross_attn_type
        self.use_face_class_head = use_face_class_head
        self.use_gaze_quality_head = use_gaze_quality_head
        self.detach_gaze_quality_head = detach_gaze_quality_head
        self.use_dense_gaze_heatmap_head = use_dense_gaze_heatmap_head
        if (
            gaze_cross_attn_type == "single_scale_dot_product"
            and use_dense_gaze_heatmap_head
        ):
            raise ValueError(
                "single_scale_dot_product directly produces the gaze heatmap"
            )
        if use_unified_gaze_field and (
            use_dense_gaze_heatmap_head
            or gaze_cross_attn_type == "single_scale_dot_product"
        ):
            raise ValueError(
                "use_unified_gaze_field is only supported with the default "
                "MLP gaze heatmap head"
            )
        self.use_unified_gaze_field = use_unified_gaze_field
        # use_query_heatmap_head=False removes the MLP heat-map head M_i: the
        # spatial logits are then I_i + S alone, and (under the unified field)
        # the out-of-frame bin is read from a learnable outside token.
        self.use_query_heatmap_head = use_query_heatmap_head
        if not use_query_heatmap_head:
            # The scene term S (saf_fuse) is optional here: I_i alone is a valid
            # per-person heat-map source, which is what the "noS" ablation runs.
            if not (use_saf and use_gaze_interaction):
                raise ValueError(
                    "use_query_heatmap_head=False needs use_saf and "
                    "use_gaze_interaction: I_i (+ S) is the only heat-map source"
                )
            if (
                use_dense_gaze_heatmap_head
                or gaze_cross_attn_type == "single_scale_dot_product"
                or use_gaze_heatmap_residual_refinement
            ):
                raise ValueError(
                    "use_query_heatmap_head=False is incompatible with the "
                    "dense head, single_scale_dot_product and residual refinement"
                )
        if use_gaze_heatmap_residual_refinement and use_dense_gaze_heatmap_head:
            raise ValueError(
                "use_gaze_heatmap_residual_refinement is only supported when "
                "use_dense_gaze_heatmap_head=False"
            )
        self.use_gaze_heatmap_residual_refinement = (
            use_gaze_heatmap_residual_refinement
        )
        self.use_gaze_heatmap_residual_gating = use_gaze_heatmap_residual_gating
        self.use_gaze_point_denoising = use_gaze_point_denoising
        self.gaze_point_noise_scale = gaze_point_noise_scale
        self.gaze_point_denoising_embed_scale = gaze_point_denoising_embed_scale
        self.gaze_point_denoising_include_outside = (
            gaze_point_denoising_include_outside
        )
        self.use_predicted_bbox_gaze_condition = (
            use_predicted_bbox_gaze_condition
        )
        self.use_roi_head_gaze_condition = use_roi_head_gaze_condition
        self.use_person_conditioned_gaze_attention = (
            use_person_conditioned_gaze_attention
        )
        self.gaze_head_roi_size = gaze_head_roi_size
        self.encoder_only_detection = encoder_only_detection
        self.return_encoder_proposal_outputs = return_encoder_proposal_outputs
        self.return_encoder_topk_outputs = (
            return_encoder_proposal_outputs or encoder_only_detection
        )

        query_dims = self._build_query_dims(hidden_dim, num_layers, layer_scale)
        if use_face_class_head:
            self.gaze_face_class_embed = nn.Linear(hidden_dim, 2)
        if self.use_roi_head_gaze_condition:
            self.gaze_head_roi_embed = nn.Sequential(
                nn.Flatten(1),
                nn.Linear(hidden_dim * gaze_head_roi_size**2, hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(hidden_dim),
            )
            self.gaze_head_roi_proj = nn.ModuleList(
                [
                    nn.Identity()
                    if dim == hidden_dim
                    else nn.Linear(hidden_dim, dim)
                    for dim in query_dims
                ]
            )
        self.gaze_memory_proj = nn.ModuleList()
        if gaze_cross_attn_type != "none":
            self.gaze_memory_proj.extend(
                nn.Identity() if dim == hidden_dim else nn.Linear(hidden_dim, dim)
                for dim in query_dims
            )
        self.gaze_blocks = nn.ModuleList()
        if gaze_cross_attn_type not in ("none", "single_scale_dot_product"):
            gaze_block_cls = (
                GlobalGazeDeformableCrossAttentionBlock
                if gaze_cross_attn_type == "global_deformable"
                else GlobalGazeCrossAttentionBlock
            )
            gaze_block_kwargs = {
                "n_head": nhead,
                "dim_feedforward": gaze_dim_feedforward,
                "dropout": gaze_dropout,
                "activation": activation,
                "use_person_conditioning": use_person_conditioned_gaze_attention,
                "person_dim": hidden_dim,
                "person_num_tokens": gaze_head_roi_size**2,
            }
            if gaze_cross_attn_type == "global_deformable":
                gaze_block_kwargs.update(
                    {
                        "num_levels": num_levels,
                        "num_points": num_points,
                        "cross_attn_method": cross_attn_method,
                        "reference_box": gaze_deformable_reference_box,
                        "use_self_attn": gaze_deformable_use_self_attn,
                    }
                )
            self.gaze_blocks.extend(
                gaze_block_cls(d_model=dim, **gaze_block_kwargs)
                for dim in query_dims
            )
        if not use_unified_gaze_field:
            self.gaze_watch_outside_embed = nn.ModuleList(
                [MLP(dim, dim, 1, 1) for dim in query_dims]
            )
        if use_gaze_quality_head:
            self.gaze_quality_embed = nn.ModuleList(
                [MLP(dim, dim, 1, 1) for dim in query_dims]
            )
        if gaze_cross_attn_type == "single_scale_dot_product":
            self.gaze_dot_product_head = SingleScaleGazeDotProductHead(
                gaze_heatmap_size
            )
        elif self.use_dense_gaze_heatmap_head:
            self.dense_gaze_heatmap_head = DenseGazeHeatmapHead(
                hidden_dim=hidden_dim,
                query_dims=query_dims,
                gaze_heatmap_size=gaze_heatmap_size,
            )
        else:
            heatmap_out_dim = gaze_heatmap_size**2 + (
                1 if use_unified_gaze_field else 0
            )
            if use_query_heatmap_head:
                self.gaze_heatmap_embed = nn.ModuleList(
                    [MLP(dim, 256, heatmap_out_dim, 5) for dim in query_dims]
                )
        self.gaze_saf = None
        if saf_field_source not in ("pixels", "encoder"):
            raise ValueError("saf_field_source must be 'pixels' or 'encoder'")
        if saf_field_source == "encoder" and not use_saf:
            raise ValueError("saf_field_source='encoder' requires use_saf=True")
        if use_saf or use_gaze_interaction:
            if self.use_dense_gaze_heatmap_head or (
                gaze_cross_attn_type == "single_scale_dot_product"
            ):
                raise ValueError(
                    "the Scene Attention Field / interaction term extend the MLP "
                    "gaze heatmap head only"
                )
            if saf_fuse and not use_saf:
                raise ValueError("saf_fuse requires use_saf=True")
            self.gaze_saf = SceneAttentionField(
                hidden_dim=hidden_dim,
                query_dims=query_dims,
                num_channels=saf_num_channels,
                size=gaze_heatmap_size,
                use_field=use_saf,
                use_scene_term=saf_fuse,
                use_interaction=use_gaze_interaction,
                detach_scene_term=saf_detach_fuse,
                use_outside_token=(
                    not use_query_heatmap_head and use_unified_gaze_field
                ),
                field_source=saf_field_source,
            )
        if (
            not self.use_dense_gaze_heatmap_head
            and self.use_gaze_heatmap_residual_refinement
            and self.use_gaze_heatmap_residual_gating
        ):
            gate_init = float(gaze_heatmap_residual_gate_init)
            if not 0.0 < gate_init < 1.0:
                raise ValueError("gaze_heatmap_residual_gate_init must be in (0, 1)")
            gate_logit = math.log(gate_init / (1.0 - gate_init))
            self.gaze_heatmap_embed_residual_gate_logits = nn.Parameter(
                torch.full((len(query_dims),), gate_logit)
            )

    def _build_query_dims(self, hidden_dim, num_layers, layer_scale):
        scaled_dim = round(layer_scale * hidden_dim)
        return [hidden_dim for _ in range(self.eval_idx + 1)] + [
            scaled_dim for _ in range(num_layers - self.eval_idx - 1)
        ]

    def _get_gaze_memory(self, memory, spatial_shapes):
        if self.training or self.eval_spatial_size is None:
            _, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)
        else:
            valid_mask = self.valid_mask

        if memory.shape[0] > 1:
            valid_mask = valid_mask.repeat(memory.shape[0], 1, 1)

        return valid_mask.to(memory.dtype) * memory

    def _get_gaze_head_roi_features(self, spatial_feat, boxes):
        batch_size, _, height, width = spatial_feat.shape
        boxes = box_cxcywh_to_xyxy(boxes.detach()).clamp(0, 1)
        boxes = boxes * boxes.new_tensor([width, height, width, height])
        batch_indices = torch.arange(
            batch_size,
            device=boxes.device,
            dtype=boxes.dtype,
        ).repeat_interleave(boxes.shape[1]).unsqueeze(1)
        rois = torch.cat((batch_indices, boxes.flatten(0, 1)), dim=1)
        head_roi = roi_align(
            spatial_feat,
            rois,
            output_size=self.gaze_head_roi_size,
            spatial_scale=1.0,
            sampling_ratio=2,
            aligned=True,
        )
        return head_roi.view(
            batch_size,
            boxes.shape[1],
            spatial_feat.shape[1],
            self.gaze_head_roi_size,
            self.gaze_head_roi_size,
        )

    def _run_gaze_branch(
        self,
        dec_out_hs,
        memory,
        spatial_feat=None,
        layer_indices=None,
        spatial_shapes=None,
        gaze_query_pos=None,
        gaze_head_roi=None,
        gaze_head_roi_tokens=None,
        saf_state=None,
    ):
        if layer_indices is not None:
            layer_indices = list(layer_indices)
        elif self.training or (
            self.use_gaze_heatmap_residual_refinement and dec_out_hs.shape[0] > 1
        ):
            layer_indices = list(range(dec_out_hs.shape[0]))
        else:
            layer_indices = [self.eval_idx]

        gaze_watch_outside = []
        gaze_heatmap = []
        gaze_heatmap_logits = []
        gaze_quality = []
        gaze_queries = []
        accumulated_heatmap_logits = None

        for query_idx, layer_idx in enumerate(layer_indices):
            query_features = dec_out_hs[query_idx]
            if gaze_query_pos is not None:
                query_features = query_features + gaze_query_pos
            if gaze_head_roi is not None:
                query_features = query_features + self.gaze_head_roi_proj[
                    layer_idx
                ](gaze_head_roi)
            gaze_queries.append(query_features)
            if self.use_gaze_quality_head:
                quality_input = (
                    query_features.detach()
                    if self.detach_gaze_quality_head
                    else query_features
                )
                gaze_quality.append(
                    self.gaze_quality_embed[layer_idx](quality_input)
                )
            if self.gaze_cross_attn_type == "none":
                fused_query = query_features
            else:
                layer_memory = self.gaze_memory_proj[layer_idx](memory)
                if self.gaze_cross_attn_type == "single_scale_dot_product":
                    if spatial_shapes is None:
                        raise ValueError(
                            "spatial_shapes is required for single-scale dot product"
                        )
                    fused_query = query_features
                else:
                    if self.gaze_cross_attn_type == "global_deformable":
                        if spatial_shapes is None:
                            raise ValueError(
                                "spatial_shapes is required for global_deformable "
                                "gaze attention"
                            )
                        block_args = (query_features, layer_memory, spatial_shapes)
                    else:
                        block_args = (query_features, layer_memory)
                    fused_query = self.gaze_blocks[layer_idx](
                        *block_args,
                        person_tokens=gaze_head_roi_tokens,
                    )

            if not self.use_unified_gaze_field:
                gaze_watch_outside.append(
                    self.gaze_watch_outside_embed[layer_idx](fused_query)
                )

            if not self.use_dense_gaze_heatmap_head:
                if self.gaze_cross_attn_type == "single_scale_dot_product":
                    heatmap_logits = self.gaze_dot_product_head(
                        fused_query,
                        layer_memory,
                        spatial_shapes,
                    )
                elif self.use_query_heatmap_head:
                    heatmap_logits = self.gaze_heatmap_embed[layer_idx](fused_query)
                else:
                    heatmap_logits = None  # I_i (+ S) below is the whole field
                if self.use_gaze_heatmap_residual_refinement:
                    if accumulated_heatmap_logits is not None:
                        if self.use_gaze_heatmap_residual_gating:
                            residual_gate = torch.sigmoid(
                                self.gaze_heatmap_embed_residual_gate_logits[
                                    layer_idx
                                ]
                            ).to(dtype=heatmap_logits.dtype)
                            accumulated_heatmap_logits = (
                                accumulated_heatmap_logits
                                + residual_gate * heatmap_logits
                            )
                        else:
                            accumulated_heatmap_logits = (
                                accumulated_heatmap_logits + heatmap_logits
                            )
                    else:
                        accumulated_heatmap_logits = heatmap_logits
                    heatmap_logits = accumulated_heatmap_logits
                if heatmap_logits is None and saf_state is None:
                    raise ValueError(
                        "use_query_heatmap_head=False requires saf_state"
                    )
                if saf_state is not None:
                    # logits_i = M_i (query MLP, optional) + I_i (person-scene
                    #            interaction) + S (shared scene term), all on
                    #            the same grid. Without M_i the unified field's
                    #            outside bin is m_i = <W_l q_i, p_out>.
                    extra = None
                    outside = None
                    if self.gaze_saf.use_interaction:
                        read_outside = (
                            heatmap_logits is None and self.use_unified_gaze_field
                        )
                        if read_outside:
                            extra, outside = self.gaze_saf.interaction(
                                saf_state["pixels"],
                                query_features,
                                layer_idx,
                                return_outside=True,
                            )
                        else:
                            extra = self.gaze_saf.interaction(
                                saf_state["pixels"], query_features, layer_idx
                            )
                        extra = extra.flatten(-2)
                    if saf_state.get("scene") is not None:
                        scene = saf_state["scene"].flatten(-2)
                        extra = scene if extra is None else extra + scene
                    if heatmap_logits is None:
                        heatmap_logits = (
                            torch.cat([extra, outside], dim=-1)
                            if outside is not None
                            else extra
                        )
                    elif extra is not None:
                        heatmap_logits = _add_pixel_logits(heatmap_logits, extra)
                gaze_heatmap_logits.append(heatmap_logits)
                if self.use_unified_gaze_field:
                    pixel_probs, outside_log_odds = unified_gaze_field_outputs(
                        heatmap_logits
                    )
                    gaze_heatmap.append(pixel_probs)
                    gaze_watch_outside.append(outside_log_odds)
                else:
                    gaze_heatmap.append(heatmap_logits.sigmoid())

        if self.use_dense_gaze_heatmap_head:
            if spatial_feat is None:
                raise ValueError(
                    "spatial_feat is required when use_dense_gaze_heatmap_head=True"
                )
            gaze_heatmap_logits = [
                heatmap.flatten(-2)
                for heatmap in self.dense_gaze_heatmap_head(
                    spatial_feat,
                    gaze_queries,
                    layer_indices,
                )
            ]
            gaze_heatmap = [heatmap.sigmoid() for heatmap in gaze_heatmap_logits]

        return (
            torch.stack(gaze_watch_outside),
            torch.stack(gaze_heatmap),
            torch.stack(gaze_heatmap_logits),
            torch.stack(gaze_quality) if gaze_quality else None,
        )

    def _get_gaze_point_denoising_inputs(self, targets, dn_meta, device, dtype):
        if (
            not self.use_gaze_point_denoising
            or targets is None
            or dn_meta is None
        ):
            return None

        dn_num, _ = dn_meta["dn_num_split"]
        num_group = dn_meta["dn_num_group"]
        if dn_num == 0 or num_group == 0:
            return None

        max_gt_num = dn_num // (2 * num_group)
        bs = len(targets)
        noisy_points = torch.zeros(bs, dn_num, 2, device=device, dtype=dtype)
        target_indices = torch.full(
            (bs, dn_num),
            -1,
            device=device,
            dtype=torch.long,
        )
        valid_mask = torch.zeros(bs, dn_num, device=device, dtype=torch.bool)
        dn_group_offsets = (
            torch.arange(num_group, device=device, dtype=torch.long)
            * (2 * max_gt_num)
        )

        for batch_idx, target in enumerate(targets):
            num_gt = min(len(target["labels"]), max_gt_num)
            if num_gt == 0:
                continue

            has_gaze_gt = target["has_gaze_gt"]
            has_outside_gt = target["has_outside_gt"]
            gaze_points = target["gaze_points"]
            gaze_points_padding = target["gaze_points_padding"]
            gaze_watch_outside = target["gaze_watch_outside"]

            for target_idx in range(num_gt):
                has_outside = bool(has_outside_gt[target_idx])
                is_outside = has_outside and bool(gaze_watch_outside[target_idx])
                has_point = bool(has_gaze_gt[target_idx].item())
                include_outside = (
                    self.gaze_point_denoising_include_outside
                    and has_outside
                    and is_outside
                )
                if not has_point and not include_outside:
                    continue

                dn_slots = dn_group_offsets + target_idx
                target_indices[batch_idx, dn_slots] = target_idx
                valid_mask[batch_idx, dn_slots] = True

                if is_outside:
                    continue

                points = gaze_points[target_idx].to(device=device, dtype=dtype)
                point_mask = ~gaze_points_padding[target_idx].to(device=device)
                points = points[point_mask]
                if points.numel() == 0:
                    continue

                clean_point = points.reshape(-1, 2)[0].clamp(0.0, 1.0)
                noise = torch.empty(
                    num_group,
                    2,
                    device=device,
                    dtype=dtype,
                ).uniform_(
                    -self.gaze_point_noise_scale,
                    self.gaze_point_noise_scale,
                )
                noisy_points[batch_idx, dn_slots] = (
                    clean_point.unsqueeze(0) + noise
                ).clamp(0.0, 1.0)

        if not valid_mask.any():
            return None

        return {
            "noisy_points": noisy_points,
            "target_indices": target_indices,
            "valid_mask": valid_mask,
        }

    @staticmethod
    def _encode_gaze_points(points, dim):
        num_pos_feats = max(dim // 4, 1)
        dim_t = torch.arange(
            num_pos_feats,
            device=points.device,
            dtype=points.dtype,
        )
        dim_t = 10000 ** (
            2 * torch.div(dim_t, 2, rounding_mode="floor") / num_pos_feats
        )

        point_embed = points[..., None] * (2.0 * math.pi) / dim_t
        point_embed = torch.stack(
            (point_embed.sin(), point_embed.cos()),
            dim=-1,
        ).flatten(-3)

        if point_embed.shape[-1] < dim:
            point_embed = F.pad(point_embed, (0, dim - point_embed.shape[-1]))
        return point_embed[..., :dim]

    def _inject_gaze_point_denoising(self, dn_dec_out_hs, dn_gaze_inputs):
        if dn_dec_out_hs is None or dn_gaze_inputs is None:
            return None

        noisy_points = dn_gaze_inputs["noisy_points"]
        valid_mask = dn_gaze_inputs["valid_mask"].unsqueeze(-1).to(
            dtype=dn_dec_out_hs.dtype
        )
        dn_dec_out_hs = dn_dec_out_hs.clone()
        for layer_idx in range(dn_dec_out_hs.shape[0]):
            point_embed = self._encode_gaze_points(
                noisy_points,
                dn_dec_out_hs[layer_idx].shape[-1],
            )
            dn_dec_out_hs[layer_idx] = (
                dn_dec_out_hs[layer_idx]
                + point_embed * valid_mask * self.gaze_point_denoising_embed_scale
            )
        return dn_dec_out_hs

    def _get_encoder_topk_outputs(self, memory, spatial_shapes):
        if self.training or self.eval_spatial_size is None:
            anchors, valid_mask = self._generate_anchors(
                spatial_shapes,
                device=memory.device,
            )
        else:
            anchors = self.anchors
            valid_mask = self.valid_mask

        if memory.shape[0] > 1:
            anchors = anchors.repeat(memory.shape[0], 1, 1)
            valid_mask = valid_mask.repeat(memory.shape[0], 1, 1)

        valid_memory = valid_mask.to(memory.dtype) * memory
        enc_outputs_logits = self.enc_score_head(valid_memory)
        enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
            valid_memory,
            enc_outputs_logits,
            anchors,
            self.num_queries,
        )
        enc_topk_bboxes = F.sigmoid(
            self.enc_bbox_head(enc_topk_memory) + enc_topk_anchors
        )
        return valid_memory, enc_topk_memory, enc_topk_logits, enc_topk_bboxes

    def _forward_encoder_only_detection(
        self,
        memory,
        spatial_shapes,
        spatial_feat=None,
    ):
        (
            gaze_memory,
            enc_topk_memory,
            enc_topk_logits,
            enc_topk_bboxes,
        ) = self._get_encoder_topk_outputs(memory, spatial_shapes)

        saf_state = None
        if self.gaze_saf is not None:
            if spatial_feat is None:
                raise ValueError("spatial_feat is required for the Scene Attention Field")
            saf_state = self.gaze_saf(spatial_feat)
        (
            out_gaze_watch_outside,
            out_gaze_heatmap,
            out_gaze_heatmap_logits,
            out_gaze_quality,
        ) = self._run_gaze_branch(
            enc_topk_memory.unsqueeze(0),
            gaze_memory,
            spatial_feat,
            layer_indices=[self.eval_idx],
            spatial_shapes=spatial_shapes,
            saf_state=saf_state,
        )

        out = {
            "pred_logits": enc_topk_logits,
            "pred_boxes": enc_topk_bboxes,
            "pred_gaze_watch_outside": out_gaze_watch_outside[-1],
            "pred_gaze_heatmap": out_gaze_heatmap[-1],
            "pred_gaze_heatmap_logits": out_gaze_heatmap_logits[-1],
        }
        if out_gaze_quality is not None:
            out["pred_gaze_quality"] = out_gaze_quality[-1]
        return out

    def forward(self, feats, targets=None, spatial_feat=None):
        memory, spatial_shapes = self._get_encoder_input(feats)

        if self.encoder_only_detection:
            return self._forward_encoder_only_detection(
                memory,
                spatial_shapes,
                spatial_feat,
            )

        if self.training and self.num_denoising > 0:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = (
                get_contrastive_denoising_training_group(
                    targets,
                    self.num_classes,
                    self.num_queries,
                    self.denoising_class_embed,
                    num_denoising=self.num_denoising,
                    label_noise_ratio=self.label_noise_ratio,
                    box_noise_scale=self.box_noise_scale,
                )
            )
        else:
            denoising_logits, denoising_bbox_unact, attn_mask, dn_meta = (
                None,
                None,
                None,
                None,
            )

        (
            init_ref_contents,
            init_ref_points_unact,
            enc_topk_bboxes_list,
            enc_topk_logits_list,
        ) = self._get_decoder_input(
            memory,
            spatial_shapes,
            denoising_logits,
            denoising_bbox_unact,
        )

        (
            out_bboxes,
            out_logits,
            out_corners,
            out_refs,
            _,
            pre_bboxes,
            pre_logits,
            _,
            dec_out_hs,
        ) = self.decoder(
            None,
            init_ref_contents,
            init_ref_points_unact,
            memory,
            spatial_shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            self.pre_bbox_head,
            self.integral,
            self.up,
            self.reg_scale,
            attn_mask=attn_mask,
            dn_meta=dn_meta,
            return_query_features=True,
            return_all_query_features=self.use_gaze_heatmap_residual_refinement,
        )

        s_idx = dn_meta["dn_num_split"] if dn_meta is not None else None
        dn_dec_out_hs = None
        if self.training and dn_meta is not None:
            dn_pre_logits, pre_logits = self._split(pre_logits, 1, s_idx)
            dn_pre_bboxes, pre_bboxes = self._split(pre_bboxes, 1, s_idx)

            dn_out_logits, out_logits = self._split(out_logits, 2, s_idx)
            dn_out_bboxes, out_bboxes = self._split(out_bboxes, 2, s_idx)
            dn_out_corners, out_corners = self._split(out_corners, 2, s_idx)
            dn_out_refs, out_refs = self._split(out_refs, 2, s_idx)
            dn_dec_out_hs, dec_out_hs = self._split(dec_out_hs, 2, s_idx)

        gaze_memory = self._get_gaze_memory(memory, spatial_shapes)
        gaze_query_pos = None
        if self.use_predicted_bbox_gaze_condition:
            gaze_query_pos = self.query_pos_head(
                out_bboxes[-1].detach()
            ).clamp(min=-10, max=10).detach()
        gaze_head_roi = None
        gaze_head_roi_tokens = None
        if (
            self.use_roi_head_gaze_condition
            or self.use_person_conditioned_gaze_attention
        ):
            gaze_head_roi_features = self._get_gaze_head_roi_features(
                spatial_feat,
                out_bboxes[-1],
            )
            if self.use_roi_head_gaze_condition:
                gaze_head_roi = self.gaze_head_roi_embed(
                    gaze_head_roi_features.flatten(0, 1)
                ).view(
                    gaze_head_roi_features.shape[0],
                    gaze_head_roi_features.shape[1],
                    -1,
                )
            if self.use_person_conditioned_gaze_attention:
                gaze_head_roi_tokens = gaze_head_roi_features.flatten(-2).transpose(
                    -1,
                    -2,
                )
        saf_state = None
        if self.gaze_saf is not None:
            if spatial_feat is None:
                raise ValueError("spatial_feat is required for the Scene Attention Field")
            saf_state = self.gaze_saf(spatial_feat)
        dn_gaze_outputs = None
        dn_gaze_inputs = self._get_gaze_point_denoising_inputs(
            targets,
            dn_meta,
            dec_out_hs.device,
            dec_out_hs.dtype,
        )
        dn_dec_out_hs = self._inject_gaze_point_denoising(
            dn_dec_out_hs,
            dn_gaze_inputs,
        )
        if dn_dec_out_hs is not None:
            (
                dn_gaze_watch_outside,
                dn_gaze_heatmap,
                dn_gaze_heatmap_logits,
                _,
            ) = self._run_gaze_branch(
                dn_dec_out_hs,
                gaze_memory,
                spatial_feat,
                spatial_shapes=spatial_shapes,
                saf_state=saf_state,
            )
            dn_gaze_outputs = {
                "pred_gaze_watch_outside": dn_gaze_watch_outside[-1],
                "pred_gaze_heatmap": dn_gaze_heatmap[-1],
                "pred_gaze_heatmap_logits": dn_gaze_heatmap_logits[-1],
                "target_indices": dn_gaze_inputs["target_indices"],
                "valid_mask": dn_gaze_inputs["valid_mask"],
            }

        (
            out_gaze_watch_outside,
            out_gaze_heatmap,
            out_gaze_heatmap_logits,
            out_gaze_quality,
        ) = self._run_gaze_branch(
            dec_out_hs,
            gaze_memory,
            spatial_feat,
            spatial_shapes=spatial_shapes,
            gaze_query_pos=gaze_query_pos,
            gaze_head_roi=gaze_head_roi,
            gaze_head_roi_tokens=gaze_head_roi_tokens,
            saf_state=saf_state,
        )
        out_face_logits = (
            self.gaze_face_class_embed(dec_out_hs)
            if self.use_face_class_head
            else None
        )

        out = {
            "pred_logits": out_logits[-1],
            "pred_boxes": out_bboxes[-1],
            "pred_corners": out_corners[-1],
            "ref_points": out_refs[-1],
            "up": self.up,
            "reg_scale": self.reg_scale,
            "pred_gaze_watch_outside": out_gaze_watch_outside[-1],
            "pred_gaze_heatmap": out_gaze_heatmap[-1],
            "pred_gaze_heatmap_logits": out_gaze_heatmap_logits[-1],
        }
        if out_face_logits is not None:
            out["pred_face_logits"] = out_face_logits[-1]
        if out_gaze_quality is not None:
            out["pred_gaze_quality"] = out_gaze_quality[-1]
        if saf_state is not None and "field" in saf_state:
            out["pred_saf_logits"] = saf_state["field"]
        if self.return_encoder_proposal_outputs:
            if not enc_topk_logits_list or not enc_topk_bboxes_list:
                raise RuntimeError(
                    "Encoder proposal outputs were requested but not produced."
                )
            out["encoder_proposal_outputs"] = {
                "pred_logits": enc_topk_logits_list[-1],
                "pred_boxes": enc_topk_bboxes_list[-1],
            }
        if dn_gaze_outputs is not None:
            out["dn_gaze_outputs"] = dn_gaze_outputs

        if self.training and self.aux_loss:
            aux_outputs = self._set_gaze_aux_loss(
                out_logits[:-1],
                out_bboxes[:-1],
                out_corners[:-1],
                out_refs[:-1],
                out_gaze_watch_outside[:-1],
                out_gaze_heatmap[:-1],
                out_gaze_heatmap_logits[:-1],
                out_corners[-1],
                out_logits[-1],
            )
            if out_face_logits is not None:
                for aux_output, face_logits in zip(
                    aux_outputs,
                    out_face_logits[:-1],
                ):
                    aux_output["pred_face_logits"] = face_logits
            if out_gaze_quality is not None:
                for aux_output, aux_gaze_quality in zip(
                    aux_outputs,
                    out_gaze_quality[:-1],
                ):
                    aux_output["pred_gaze_quality"] = aux_gaze_quality
            out["aux_outputs"] = aux_outputs
            out["enc_aux_outputs"] = self._set_bbox_aux_loss(
                enc_topk_logits_list,
                enc_topk_bboxes_list,
            )
            out["pre_outputs"] = {
                "pred_logits": pre_logits,
                "pred_boxes": pre_bboxes,
            }
            out["enc_meta"] = {
                "class_agnostic": self.query_select_method == "agnostic"
            }
            if dn_meta is not None:
                out["dn_outputs"] = self._set_aux_loss2(
                    dn_out_logits,
                    dn_out_bboxes,
                    dn_out_corners,
                    dn_out_refs,
                    None,
                    dn_out_corners[-1],
                    dn_out_logits[-1],
                )
                out["dn_pre_outputs"] = {
                    "pred_logits": dn_pre_logits,
                    "pred_boxes": dn_pre_bboxes,
                }
                out["dn_meta"] = dn_meta

        return out

    @torch.jit.unused
    def _set_gaze_aux_loss(
        self,
        outputs_class,
        outputs_coord,
        outputs_corners,
        outputs_ref,
        outputs_watch_outside,
        outputs_gaze_heatmap,
        outputs_gaze_heatmap_logits,
        teacher_corners=None,
        teacher_logits=None,
    ):
        return [
            {
                "pred_logits": a,
                "pred_boxes": b,
                "pred_corners": c,
                "ref_points": d,
                "pred_gaze_watch_outside": e,
                "pred_gaze_heatmap": f,
                "pred_gaze_heatmap_logits": g,
                "teacher_corners": teacher_corners,
                "teacher_logits": teacher_logits,
            }
            for a, b, c, d, e, f, g in zip(
                outputs_class,
                outputs_coord,
                outputs_corners,
                outputs_ref,
                outputs_watch_outside,
                outputs_gaze_heatmap,
                outputs_gaze_heatmap_logits,
            )
        ]

    @torch.jit.unused
    def _set_bbox_aux_loss(self, outputs_class, outputs_coord):
        return [
            {
                "pred_logits": a,
                "pred_boxes": b,
            }
            for a, b in zip(outputs_class, outputs_coord)
        ]
