from ..core import register
from ..edgecrafter.modeling import _ECBase


@register()
class EdgeGaze(_ECBase):
    _DETECTION_DECODER_MODULES = (
        "input_proj",
        "decoder",
        "enc_score_head",
        "enc_bbox_head",
        "query_pos_head",
        "pre_bbox_head",
        "dec_score_head",
        "dec_bbox_head",
    )

    def _iter_detection_modules(self):
        yield self.backbone
        yield self.encoder
        for name in self._DETECTION_DECODER_MODULES:
            module = getattr(self.decoder, name, None)
            if module is not None:
                yield module

    def set_detection_path_frozen(self, frozen: bool = True):
        self._detection_path_frozen = frozen
        for module in self._iter_detection_modules():
            module.train(not frozen)
            for param in module.parameters():
                if param.is_floating_point() or param.is_complex():
                    param.requires_grad_(not frozen)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and getattr(self, "_detection_path_frozen", False):
            for module in self._iter_detection_modules():
                module.eval()
        return self

    def forward(self, x, targets=None):
        x = self.forward_features(x)
        spatial_feat = x[0]
        return self.decoder(x, targets, spatial_feat)
