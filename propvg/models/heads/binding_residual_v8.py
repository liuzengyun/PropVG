"""V7 objectives and retrieval, with candidate appearance restored to scoring."""
import hashlib
import json

import torch
from torch import nn

from .binding_residual_v5 import LocalBindingResidualScoring
from .binding_residual_v7 import ReferenceOnlyBindingResidualScoring


class CandidateBindingResidualScoring(ReferenceOnlyBindingResidualScoring):
    def __init__(self, version="v8", **kwargs):
        if version != "v8":
            raise ValueError("CandidateBindingResidualScoring requires version='v8'")
        super().__init__(version="v7", **kwargs)
        self.version = "v8"
        dim = self.text_projection.out_features
        self.target_projection = nn.Linear(self.reference_projection.in_features, dim)
        # Only the scoring inputs change. Attention, sparse pooling, controls,
        # losses, and all gradient routing remain inherited from v7/v5.
        self.pair_encoder[0] = nn.Linear(3 * dim, dim)
        self.support[0] = nn.Linear(3 * dim, dim)
        policy = dict(parent_signature=self.policy_signature.tolist(), version="v8",
                      pair="target_reference_geometry_v1",
                      support="target_text_mean_pooled_relations_v1")
        digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).digest()
        self.policy_signature.copy_(torch.tensor(list(digest), dtype=torch.uint8))
        self.schema_version.fill_(17)

    def _encode_local_pair(self, target, reference, geometry):
        return self.pair_encoder(torch.cat((target, reference, geometry), -1))

    # Exact compact v5 scorer: restore target input at relation encoding and
    # support readout, while inheriting the v7 binding-ranking loss unchanged.
    _score_local = LocalBindingResidualScoring._score_local
