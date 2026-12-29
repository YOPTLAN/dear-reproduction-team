"""End-to-end Improved DEAR detector (DEAR-c backbone + gate + CR/DR modules).

Loads the official DEAR-c checkpoint (backbone + RAD gate + linear head) and a trained
ImprovedHeadStack checkpoint. Runs full-resolution images without resizing, matching
DEAR's preprocessing protocol.
"""
import torch

from dear.detector.corvi_mask_gated_detector import CorviMaskGatedDetector
from dear.detector.improved_modules import ImprovedHeadStack


class ImprovedDearDetector:
    def __init__(self, base_ckpt: str = r'D:\dear\checkpoints\dear_c\model_best.pth',
                 module_ckpt: str = None, device: str = 'cuda'):
        self.device = device
        self.base = CorviMaskGatedDetector(device=device)
        self.base.load(base_ckpt)
        self.base.eval()

        self.fc_ref = self.base.model.backbone.fc
        self.stack = None
        if module_ckpt is not None:
            self.load_module(module_ckpt)
        else:
            # pure DEAR-c (linear head only, CR/DR disabled)
            self.stack = ImprovedHeadStack(2048, use_cr=False, use_dr=False, train_fc=False).to(device)
            self.stack.init_from_dear_fc(self.fc_ref)

    def load_module(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        meta = ckpt['meta']
        self.stack = ImprovedHeadStack(
            meta.get('in_features', 2048),
            use_cr=meta['use_cr'], use_dr=meta['use_dr'], train_fc=meta['train_fc'],
        ).to(self.device)
        # load non-module linear weights if train_fc else from base
        self.stack.load_state_dict(ckpt['state_dict'], strict=False)
        if not meta['train_fc']:
            self.stack.init_from_dear_fc(self.fc_ref)
        self.stack.eval()

    def eval(self):
        self.base.eval()
        if self.stack is not None:
            self.stack.eval()

    def to(self, device):
        self.device = device
        self.base.model.to(device)
        self.stack.to(device)
        return self

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        was_train = self.base.model.training
        self.base.eval()
        self.stack.eval()
        feat = self.base.model.forward_features(x)  # ResNet features + DEAR hard gate
        logits = self.stack.forward_from_map(feat)
        if was_train:
            self.base.train()
        return logits

    @torch.no_grad()
    def predict_module(self, x: torch.Tensor):
        return self.stack(self.base.model.forward_features(x))
