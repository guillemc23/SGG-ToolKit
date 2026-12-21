"""RPCM relationship predictor (inference), ported from the STAR toolkit.

RPCM (``relation_head/roi_relation_predictors.py``, class ``RPCM``) predicts the predicate of
every candidate pair in four steps:

1. :class:`PairwiseFeatureExtractor` (legacy ``model_msg_passing.PairwiseFeatureExtractor``)
   turns detector RoI features, word embeddings and box geometry into object features, and
   object-pair features plus union-region features into relation features.
2. A graph network (:class:`GraphCollect`, legacy ``agcn._GraphConvolutionLayer_Collect``)
   refines both for a few steps by averaging messages between objects and relations.
3. Object labels are refined (SGCls) or taken from the input (PredCls).
4. Subject and object are fused with their class embeddings (as in PE-Net), the union feature
   is subtracted, and predicates are scored by cosine similarity to predicate prototypes
   projected from word embeddings.

Submodule names follow the legacy checkpoint, so converted weights load without renaming.
Only inference is ported: the training losses and the k-means prototype clustering (which
does not affect the logits) are left out, as are the legacy modules that the forward pass
never uses (``project_head2``, ``linear_rel_rep2``, ``norm_rel_rep2``, ``linear_pred``).

Object classes and predicates are background-first: index ``0`` is the background.
"""

import itertools
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from eosgg.models.relation.geometry import box_info, pair_info, position_info
from eosgg.models.relation.objects import greedy_class_nms

__all__ = [
    "MLP",
    "GraphCollect",
    "PairwiseFeatureExtractor",
    "RPCMConfig",
    "RPCMPredictor",
    "Task",
    "onehot_logits",
]

Task = Literal["predcls", "sgcls", "sgdet"]

_EPS = 1e-7  # legacy denominators: messages / (count + 1e-7)


@dataclass(frozen=True)
class RPCMConfig:
    """Widths of the RPCM predictor (defaults: the published STAR checkpoints).

    Attributes:
        num_classes: Object classes, without the background (STAR: 48).
        num_predicates: Predicates, without the background (STAR: 58).
        feature_dim: Width of the detector RoI and union features, of the pooled object and
            relation features and of the graph network (``CONTEXT_POOLING_DIM``).
        hidden_dim: Hidden width of the pairwise feature extractor (``CONTEXT_HIDDEN_DIM``).
        embed_dim: Word embedding width of the pairwise feature extractor (``EMBED_DIM``).
        word_dim: Word embedding width of the predictor (GloVe, 300).
        mlp_dim: Width of the fusion and prototype space (legacy ``mlp_dim``, 2048); must be
            half of ``feature_dim``.
        gcn_steps: Graph network steps (legacy ``feat_update_step``: 4 for PredCls, 3 for
            SGCls).
    """

    num_classes: int = 48
    num_predicates: int = 58
    feature_dim: int = 4096
    hidden_dim: int = 512
    embed_dim: int = 200
    word_dim: int = 300
    mlp_dim: int = 2048
    gcn_steps: int = 4

    def __post_init__(self) -> None:
        """Check that the widths fit together.

        Raises:
            ValueError: If ``feature_dim != 2 * mlp_dim``.
        """
        if self.feature_dim != 2 * self.mlp_dim:
            raise ValueError(
                f"feature_dim ({self.feature_dim}) must be twice mlp_dim ({self.mlp_dim})"
            )


class MLP(nn.Module):
    """Linear layers with ReLU between them (none after the last), legacy ``MLP``.

    Args:
        in_dim: Input width.
        hidden_dim: Width of the hidden layers.
        out_dim: Output width.
        num_layers: Number of linear layers.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int) -> None:
        """Build the layers.

        Args:
            in_dim: Input width.
            hidden_dim: Width of the hidden layers.
            out_dim: Output width.
            num_layers: Number of linear layers.
        """
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in itertools.pairwise(dims))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layers.

        Args:
            x: ``(..., in_dim)`` input.

        Returns:
            ``(..., out_dim)`` output.
        """
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


def _position_embedding() -> nn.Sequential:
    """Legacy ``pos_embed``: ``Linear(9, 32)``, BatchNorm, ``Linear(32, 128)``, ReLU.

    Returns:
        The embedding of :func:`eosgg.models.relation.geometry.position_info` rows.
    """
    return nn.Sequential(
        nn.Linear(9, 32), nn.BatchNorm1d(32, momentum=0.001), nn.Linear(32, 128), nn.ReLU()
    )


def _class_embedding(
    table: nn.Embedding, labels: torch.Tensor | None, logits: torch.Tensor | None
) -> torch.Tensor:
    """Embed classes, or class distributions when the labels are not given.

    Args:
        table: Class embeddings.
        labels: ``(N,)`` int64 classes (PredCls), or ``None``.
        logits: ``(N, C + 1)`` class logits, used when ``labels`` is ``None``.

    Returns:
        ``(N, D)`` embeddings: ``table(labels)``, else ``softmax(logits) @ table.weight``.

    Raises:
        ValueError: If both are ``None``.
    """
    if labels is not None:
        embedded: torch.Tensor = table(labels)
        return embedded
    if logits is None:
        raise ValueError("labels or logits are required")
    return F.softmax(logits, dim=1) @ table.weight


class PairwiseFeatureExtractor(nn.Module):
    """Object and relation features from RoI features, class embeddings and geometry.

    Args:
        config: Predictor widths.
    """

    def __init__(self, config: RPCMConfig) -> None:
        """Build the layers (legacy names).

        Args:
            config: Predictor widths.
        """
        super().__init__()
        vocab = config.num_classes + 1
        obj_dim, hidden, embed = config.feature_dim, config.hidden_dim, config.embed_dim
        self.hidden_dim = hidden
        self.obj_embed_on_prob_dist = nn.Embedding(vocab, embed)
        self.obj_embed_on_pred_label = nn.Embedding(vocab, embed)
        self.pos_embed = _position_embedding()
        self.obj_hidden_linear = nn.Linear(obj_dim + embed + 128, hidden)
        self.pairwise_obj_feat_updim_fc = nn.Linear(hidden + obj_dim + embed, hidden * 2)
        self.spt_emb = nn.Sequential(
            nn.Linear(32, hidden), nn.ReLU(), nn.Linear(hidden, hidden * 2), nn.ReLU()
        )
        self.pairwise_rel_feat_finalize_fc = nn.Sequential(
            nn.Linear(hidden * 2, config.feature_dim), nn.ReLU()
        )
        self.obj_feat_aug_finalize_fc = nn.Sequential(
            nn.Linear(hidden + obj_dim + embed, config.feature_dim), nn.ReLU()
        )

    def forward(
        self,
        roi_features: torch.Tensor,
        union_features: torch.Tensor,
        boxes: torch.Tensor,
        image_size: tuple[int, int],
        pairs: torch.Tensor,
        labels: torch.Tensor,
        given_labels: torch.Tensor | None,
        logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute object and relation features.

        Args:
            roi_features: ``(N, feature_dim)`` detector features of the objects.
            union_features: ``(P, feature_dim)`` features of the pairs' union regions.
            boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes in input pixels.
            image_size: ``(width, height)`` of the input image.
            pairs: ``(P, 2)`` int64 ``(subject, object)`` indices.
            labels: ``(N,)`` int64 object classes: the given ones (PredCls) or the detector's
                predictions (SGCls).
            given_labels: ``labels`` in PredCls, ``None`` in SGCls.
            logits: ``(N, C + 1)`` detector class logits (SGCls), or ``None``.

        Returns:
            ``(object_features (N, feature_dim), relation_features (P, feature_dim))``.
        """
        dist_embed = _class_embedding(self.obj_embed_on_prob_dist, given_labels, logits)
        pos = self.pos_embed(position_info(boxes, image_size))
        hidden = self.obj_hidden_linear(torch.cat((roi_features, dist_embed, pos), dim=-1))
        label_embed = self.obj_embed_on_pred_label(labels)
        augmented = torch.cat((label_embed, roi_features, hidden), dim=-1)

        both = self.pairwise_obj_feat_updim_fc(augmented).view(-1, 2, self.hidden_dim)
        info = box_info(boxes, image_size)
        subject, obj = pairs[:, 0], pairs[:, 1]
        pair_feat = torch.cat((both[subject, 0], both[obj, 1]), dim=-1)
        pair_feat = pair_feat * self.spt_emb(pair_info(info[subject], info[obj]))
        relation = union_features + self.pairwise_rel_feat_finalize_fc(pair_feat)
        return self.obj_feat_aug_finalize_fc(augmented), relation


class _CollectUnit(nn.Module):
    """One message type: ``relu(fc(source))`` averaged over the neighbours.

    Args:
        dim: Feature width.
    """

    def __init__(self, dim: int) -> None:
        """Build the message layer.

        Args:
            dim: Feature width.
        """
        super().__init__()
        self.fc = nn.Linear(dim, dim)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        """Compute the messages sent by each node.

        Args:
            source: ``(M, dim)`` sender features.

        Returns:
            ``(M, dim)`` messages.
        """
        return F.relu(self.fc(source))


class GraphCollect(nn.Module):
    """Message passing between objects and relations (legacy ``_GraphConvolutionLayer_Collect``).

    The legacy code multiplies dense ``(N + P) x (N + P)`` adjacency matrices; this computes the
    same neighbour averages with scatter-adds, so it scales to 10,000 pairs. Units, in legacy
    order: 0 subject <- its relations, 1 object <- its relations, 2 relation <- its subject,
    3 relation <- its object, 4 object <- every other object, 5 relation <- every other
    relation sharing an object with it.

    Args:
        dim: Feature width of objects and relations.
    """

    def __init__(self, dim: int) -> None:
        """Build the six message units.

        Args:
            dim: Feature width.
        """
        super().__init__()
        self.collect_units = nn.ModuleList(_CollectUnit(dim) for _ in range(6))

    def forward(
        self, objects: torch.Tensor, relations: torch.Tensor, pairs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one step: every node adds the mean of its three averaged message types.

        Args:
            objects: ``(N, dim)`` object features.
            relations: ``(P, dim)`` relation features.
            pairs: ``(P, 2)`` int64 ``(subject, object)`` indices (no duplicates, no
                self-pairs).

        Returns:
            Updated ``(objects, relations)``.
        """
        num = len(objects)
        subject, obj = pairs[:, 0], pairs[:, 1]
        units = self.collect_units

        # Objects.
        message = units[4](objects)
        from_objects = (message.sum(dim=0, keepdim=True) - message) / (num - 1 + _EPS)
        as_subject = self._mean_into(units[0](relations), subject, num)
        as_object = self._mean_into(units[1](relations), obj, num)
        new_objects = objects + (from_objects + as_subject + as_object) / 3

        # Relations.
        from_subject = units[2](objects)[subject] / (1 + _EPS)
        from_object = units[3](objects)[obj] / (1 + _EPS)
        from_relations = self._relation_neighbours(units[5](relations), pairs, num)
        new_relations = relations + (from_subject + from_object + from_relations) / 3
        return new_objects, new_relations

    @staticmethod
    def _mean_into(messages: torch.Tensor, index: torch.Tensor, num: int) -> torch.Tensor:
        """Average messages per target node.

        Args:
            messages: ``(P, dim)`` messages.
            index: ``(P,)`` int64 target node of each message.
            num: Number of target nodes.

        Returns:
            ``(num, dim)`` sums divided by ``count + 1e-7`` (zero without messages).
        """
        total = messages.new_zeros(num, messages.shape[1]).index_add_(0, index, messages)
        count = torch.bincount(index, minlength=num).to(messages.dtype)
        return total / (count[:, None] + _EPS)

    @staticmethod
    def _relation_neighbours(messages: torch.Tensor, pairs: torch.Tensor, num: int) -> torch.Tensor:
        """Average the messages of the other relations that share an object with each one.

        For relation ``i = (a, b)``, the neighbours are every relation touching ``a`` or ``b``
        except ``i``. With ``T(x)`` the sum over relations touching object ``x``, the
        neighbour sum is ``T(a) + T(b) - 2 m_i - m_(b, a)`` (the reverse pair, if present,
        touches both objects).

        Args:
            messages: ``(P, dim)`` relation messages.
            pairs: ``(P, 2)`` int64 ``(subject, object)`` indices.
            num: Number of objects.

        Returns:
            ``(P, dim)`` neighbour averages.
        """
        subject, obj = pairs[:, 0], pairs[:, 1]
        touching = messages.new_zeros(num, messages.shape[1])
        touching.index_add_(0, subject, messages).index_add_(0, obj, messages)
        count = torch.bincount(torch.cat((subject, obj)), minlength=num).to(messages.dtype)

        keys = subject * num + obj
        order = keys.argsort()
        sorted_keys = keys[order]
        reverse_keys = obj * num + subject
        position = torch.searchsorted(sorted_keys, reverse_keys).clamp(max=len(keys) - 1)
        has_reverse = sorted_keys[position] == reverse_keys
        reverse = messages[order[position]] * has_reverse[:, None].to(messages.dtype)

        total = touching[subject] + touching[obj] - 2 * messages - reverse
        neighbours = count[subject] + count[obj] - 2 - has_reverse.to(messages.dtype)
        return total / (neighbours[:, None] + _EPS)


def _fusion(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Legacy ``fusion_func``: ``relu(x + y) - (x - y) ** 2``.

    Args:
        x: ``(P, D)`` subject representations.
        y: ``(P, D)`` object representations.

    Returns:
        ``(P, D)`` fused representations.
    """
    return F.relu(x + y) - (x - y) ** 2


def onehot_logits(labels: torch.Tensor, num_classes: int, fill: float = 1000.0) -> torch.Tensor:
    """Legacy ``to_onehot``: ``fill`` at the label, ``-fill`` elsewhere.

    Args:
        labels: ``(N,)`` int64 classes.
        num_classes: Number of classes, background included.
        fill: Logit magnitude.

    Returns:
        ``(N, num_classes)`` float logits.
    """
    logits = torch.full((len(labels), num_classes), -fill, device=labels.device)
    logits[torch.arange(len(labels), device=labels.device), labels] = fill
    return logits


class RPCMPredictor(nn.Module):
    """RPCM: graph-refined pair features scored against predicate prototypes.

    Args:
        config: Predictor widths.
    """

    def __init__(self, config: RPCMConfig) -> None:
        """Build the layers (legacy names).

        Args:
            config: Predictor widths.
        """
        super().__init__()
        self.config = config
        mlp, word = config.mlp_dim, config.word_dim
        vocab, predicates = config.num_classes + 1, config.num_predicates + 1
        self.pairwise_feature_extractor = PairwiseFeatureExtractor(config)
        self.gcn_collect_feat = GraphCollect(config.feature_dim)
        self.post_emb = nn.Linear(config.feature_dim, mlp * 2)
        self.obj_embed = nn.Embedding(vocab, word)
        self.rel_embed = nn.Embedding(predicates, word)
        self.W_sub = MLP(word, mlp // 2, mlp, 2)
        self.W_obj = MLP(word, mlp // 2, mlp, 2)
        self.W_pred = MLP(word, mlp // 2, mlp, 2)
        self.gate_sub = nn.Linear(mlp * 2, mlp)
        self.gate_obj = nn.Linear(mlp * 2, mlp)
        self.gate_pred = nn.Linear(mlp * 2, mlp)
        self.vis2sem = nn.Sequential(
            nn.Linear(mlp, mlp * 2), nn.ReLU(), nn.Dropout(0.2), nn.Linear(mlp * 2, mlp)
        )
        self.project_head = MLP(mlp, mlp, mlp * 2, 2)
        self.linear_sub = nn.Linear(mlp, mlp)
        self.linear_obj = nn.Linear(mlp, mlp)
        self.linear_rel_rep = nn.Linear(mlp, mlp)
        self.norm_sub = nn.LayerNorm(mlp)
        self.norm_obj = nn.LayerNorm(mlp)
        self.norm_rel_rep = nn.LayerNorm(mlp)
        self.down_samp = MLP(config.feature_dim, mlp, mlp, 2)
        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())
        self.pos_embed = _position_embedding()
        self.obj_embed1 = nn.Embedding(vocab, word)
        self.lin_obj_cyx = nn.Linear(config.feature_dim + word + 128, config.hidden_dim)
        self.out_obj = nn.Linear(config.hidden_dim, vocab)

    def forward(
        self,
        roi_features: torch.Tensor,
        union_features: torch.Tensor,
        boxes: torch.Tensor,
        image_size: tuple[int, int],
        pairs: torch.Tensor,
        labels: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        nms_boxes: torch.Tensor | None = None,
        nms_threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict object classes and predicates.

        Give ``labels`` for PredCls (the classes are kept) or ``logits`` for SGCls and SGDet
        (the classes are refined from the detector's distribution). With ``nms_boxes``
        (SGDet), the refined classes that select the word embeddings come from the legacy
        greedy per-class NMS (:func:`~eosgg.models.relation.objects.greedy_class_nms`)
        instead of an argmax.

        Args:
            roi_features: ``(N, feature_dim)`` detector features of the objects.
            union_features: ``(P, feature_dim)`` features of the pairs' union regions.
            boxes: ``(N, 5)`` le90 or ``(N, 4)`` horizontal boxes in input pixels.
            image_size: ``(width, height)`` of the input image.
            pairs: ``(P, 2)`` int64 ``(subject, object)`` indices, ``P >= 1``.
            labels: ``(N,)`` int64 given object classes, from 1 (PredCls).
            logits: ``(N, C + 1)`` detector class logits, background first (SGCls, SGDet).
            nms_boxes: Boxes of the class NMS (SGDet; the legacy code uses the
                full-resolution detections): ``(N, 5)`` le90 boxes, or ``(N, C + 1, 4)``
                horizontal boxes per class (see
                :func:`~eosgg.models.relation.objects.greedy_class_nms`).
            nms_threshold: IoU of the class NMS (legacy
                ``TEST.RELATION.LATER_NMS_PREDICTION_THRES``: 0.5).

        Returns:
            ``(object_logits (N, C + 1), predicate_logits (P, R + 1))``, background first.
            In PredCls the object logits are ``+-1000`` one-hot rows of the given classes.

        Raises:
            ValueError: If neither ``labels`` nor ``logits`` is given.
        """
        if labels is None and logits is None:
            raise ValueError("labels (PredCls) or logits (SGCls) are required")
        vocab = self.config.num_classes + 1
        if labels is not None:
            input_labels = labels
        else:
            assert logits is not None
            input_labels = logits[:, 1:].argmax(dim=1) + 1
        objects, relations = self.pairwise_feature_extractor(
            roi_features, union_features, boxes, image_size, pairs, input_labels, labels, logits
        )
        for _ in range(self.config.gcn_steps):
            objects, relations = self.gcn_collect_feat(objects, relations, pairs)

        # Object classes.
        if labels is not None:
            object_logits = onehot_logits(labels, vocab)
            classes = labels
        else:
            pos = self.pos_embed(position_info(boxes, image_size))
            embed = _class_embedding(self.obj_embed1, None, logits)
            hidden = self.lin_obj_cyx(torch.cat((objects, embed, pos), dim=-1))
            object_logits = self.out_obj(hidden)
            if nms_boxes is None:
                classes = object_logits[:, 1:].argmax(dim=1) + 1
            else:
                classes = greedy_class_nms(
                    object_logits, nms_boxes, nms_threshold, background=-1.0, overwrite=True
                ).to(object_logits.device)

        # Subject / object fusion, computed per object then gathered per pair.
        mlp = self.config.mlp_dim
        entity = self.post_emb(objects).view(-1, 2, mlp)
        word = self.obj_embed(classes)
        subject, obj = pairs[:, 0], pairs[:, 1]
        sub = self._entity(
            self.W_sub(word)[subject], self.vis2sem(entity[:, 1])[subject], self.gate_sub
        )
        sub = self.norm_sub(F.relu(self.linear_sub(sub)) + sub)
        ob = self._entity(self.W_obj(word)[obj], self.vis2sem(entity[:, 0])[obj], self.gate_obj)
        ob = self.norm_obj(F.relu(self.linear_obj(ob)) + ob)
        fused = _fusion(sub, ob)

        union_sem = self.vis2sem(self.down_samp(relations))
        gate = torch.sigmoid(self.gate_pred(torch.cat((fused, union_sem), dim=-1)))
        rel = fused - union_sem * gate
        rel = self.norm_rel_rep(F.relu(self.linear_rel_rep(rel)) + rel)
        rel = self.project_head(F.relu(rel))
        proto = self.project_head(F.relu(self.W_pred(self.rel_embed.weight)))
        rel = rel / rel.norm(dim=1, keepdim=True)
        proto = proto / proto.norm(dim=1, keepdim=True)
        predicate_logits = rel @ proto.t() * self.logit_scale.exp()
        return object_logits, predicate_logits

    @staticmethod
    def _entity(embed: torch.Tensor, visual: torch.Tensor, gate: nn.Linear) -> torch.Tensor:
        """Class embedding plus the gated visual semantics (``W t + g * h(x)``).

        Args:
            embed: ``(P, mlp_dim)`` projected class embeddings.
            visual: ``(P, mlp_dim)`` visual features mapped to the semantic space.
            gate: Gate layer on their concatenation.

        Returns:
            ``(P, mlp_dim)`` entity representations.
        """
        return embed + visual * torch.sigmoid(gate(torch.cat((embed, visual), dim=-1)))
