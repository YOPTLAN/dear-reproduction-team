"""Improved detector modules built on top of DEAR-c (for Part 2 assignment).

Stack (input image -> frozen ResNet-50 backbone -> DEAR hard gate -> modules -> logit):
  base_gate (DEAR's RAD gate, fixed 0/1)
    -> [Module CR: Channel Recalibration, optional] SE-style soft per-channel scaling s in (0, 2)
    -> Global Average Pool + Linear head (initialized from DEAR-c's linear head)
    -> [Module DR: Dual-statistic Residual Head, optional] MLP on (mean, max) channel statistics

Exactness note: since CR's scale s > 0, mean and max over spatial dims are exactly
equivariant to s. Therefore caching per-image spatial mean and max of the gated layer4
feature map is sufficient to compute EXACT logits for all CR/DR ablation variants
without re-running the backbone.
"""
import torch
import torch.nn as nn


class ChannelRecalibration(nn.Module):
    """SE-inspired soft channel recalibration: F' = F * (2 * sigmoid(MLP(GAP(F)))).

    Initialized near identity (scale ~ 1) so training starts from DEAR-c.
    """

    def __init__(self, num_channels: int = 2048, reduction: int = 16):
        super().__init__()
        hidden = max(num_channels // reduction, 32)
        self.fc1 = nn.Linear(num_channels, hidden)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, num_channels)
        nn.init.normal_(self.fc1.weight, 0.0, 0.01)
        nn.init.constant_(self.fc1.bias, 0.0)
        nn.init.normal_(self.fc2.weight, 0.0, 0.001)
        nn.init.constant_(self.fc2.bias, 0.0)

    def forward(self, m_mean: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.sigmoid(self.fc2(self.relu(self.fc1(m_mean))))


class DualStatisticResidualHead(nn.Module):
    """Residual MLP branch on mean + max channel statistics of gated features."""

    def __init__(self, num_channels: int = 2048, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.net[0].weight, 0.0, 0.01)
        nn.init.constant_(self.net[0].bias, 0.0)
        nn.init.zeros_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)

    def forward(self, m_mean: torch.Tensor, m_max: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([m_mean, m_max], dim=1)).squeeze(1)


class ImprovedHeadStack(nn.Module):
    """Wraps DEAR-c linear head weights (buffer/init) + CR + DR modules."""

    def __init__(self, num_channels: int = 2048, use_cr: bool = True, use_dr: bool = True,
                 train_fc: bool = False, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.use_cr = use_cr
        self.use_dr = use_dr
        self.train_fc = train_fc
        self.cr = ChannelRecalibration(num_channels) if use_cr else None
        self.dr = DualStatisticResidualHead(num_channels, hidden=hidden, dropout=dropout) if use_dr else None
        self.lin_weight = nn.Parameter(torch.zeros(1, num_channels))
        self.lin_bias = nn.Parameter(torch.zeros(1))
        if not train_fc:
            self.lin_weight.requires_grad_(False)
            self.lin_bias.requires_grad_(False)

    def forward_from_stats(self, m_mean: torch.Tensor, m_max: torch.Tensor):
        if self.use_cr:
            s = self.cr(m_mean)
            sm = m_mean * s
            sx = m_max * s
        else:
            s = None
            sm, sx = m_mean, m_max
        base_logit = (sm @ self.lin_weight.t()).squeeze(1) + self.lin_bias
        if self.use_dr:
            res = self.dr(sm, sx)
            return base_logit + res
        return base_logit

    def forward_from_map(self, feat_map: torch.Tensor):
        m_mean = feat_map.mean(dim=(2, 3))
        m_max = feat_map.amax(dim=(2, 3))
        return self.forward_from_stats(m_mean, m_max)

    def init_from_dear_fc(self, fc_module: nn.Module):
        w = fc_module.weight.detach().reshape(1, -1).clone()
        b = fc_module.bias.detach().reshape(1).clone() if fc_module.bias is not None else torch.zeros(1)
        with torch.no_grad():
            self.lin_weight.copy_(w)
            self.lin_bias.copy_(b)

    def anchor_weight(self):
        # L2 distance from initial DEAR-c linear weights (call after snapshot)
        return torch.sum((self.lin_weight - self.registered_init_w) ** 2) if hasattr(self, 'registered_init_w') else (self.lin_weight ** 2).sum() * 0.0

    def snapshot_anchor(self):
        self.register_buffer('init_lin_w', self.lin_weight.detach().clone())
        self.register_buffer('init_lin_b', self.lin_bias.detach().clone())

    def l2_anchor_loss(self):
        loss = (self.lin_weight - self.init_lin_w).pow(2).sum() if hasattr(self, 'init_lin_w') else (self.lin_weight ** 2).sum() * 0.0
        return loss

    def save_ckpt(self, path: str, extra_meta=None):
        torch.save({
            'state_dict': self.state_dict(),
            'meta': {
                'use_cr': self.use_cr, 'use_dr': self.use_dr,
                'train_fc': self.train_fc, 'in_features': self.lin_weight.shape[1],
            },
            'extra': extra_meta or {},
        }, path)
