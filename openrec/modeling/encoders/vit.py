import numpy as np
import torch
from torch import nn
from torch.nn.init import kaiming_normal_, ones_, trunc_normal_, zeros_

from openrec.modeling.common import Block, PatchEmbed
from openrec.modeling.encoders.rdbaformer import RDBAFormerBlock, fit_num_heads
from openrec.modeling.encoders.svtrv2_lnconv import Feat2D, LastStage


class ViT(nn.Module):

    def __init__(
        self,
        img_size=[32, 128],
        patch_size=[4, 8],
        in_channels=3,
        out_channels=256,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU,
        last_stage=False,
        feat2d=False,
        use_cls_token=False,
        use_rdbaformer=False,
        rdba_num_heads=0,
        rdba_zone_ratio=(0.25, 0.50, 0.25),
        rdba_strip_kernel=5,
        rdba_aux_dilation=2,
        rdba_cross_num_heads=0,
        rdba_cross_window_width=9,
        rdba_patch_pool_width=4,
        rdba_patch_pool_widths=None,
        rdba_insert_layers=None,
        rdba_gate_reduction=4,
        rdba_drop_rate=0.1,
        rdba_residual=True,
        rdba_use_rtl=True,
        rdba_use_trizone=True,
        rdba_use_cross=True,
        rdba_use_patch=True,
        rdba_use_gate=True,
        **kwargs,
    ):
        super().__init__()
        self.img_size = img_size
        self.embed_dim = embed_dim
        self.out_channels = embed_dim
        self.use_cls_token = use_cls_token
        self.feat_sz = [
            img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        ]

        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels,
                                      embed_dim)
        num_patches = self.patch_embed.num_patches
        if use_cls_token:
            self.cls_token = nn.Parameter(
                torch.zeros([1, 1, embed_dim], dtype=torch.float32),
                requires_grad=True,
            )
            trunc_normal_(self.cls_token, mean=0, std=0.02)
            self.pos_embed = nn.Parameter(
                torch.zeros([1, num_patches + 1, embed_dim],
                            dtype=torch.float32),
                requires_grad=True,
            )
        else:
            self.pos_embed = nn.Parameter(
                torch.zeros([1, num_patches, embed_dim], dtype=torch.float32),
                requires_grad=True,
            )
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = np.linspace(0, drop_path_rate, depth)
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                act_layer=act_layer,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
            ) for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        self.last_stage = last_stage
        self.feat2d = feat2d
        self.use_rdbaformer = use_rdbaformer
        self.use_legacy_rdbaformer = False
        if use_rdbaformer:
            rdba_heads = fit_num_heads(
                embed_dim, rdba_num_heads if rdba_num_heads > 0 else num_heads)
            rdba_cross_heads = fit_num_heads(
                embed_dim,
                rdba_cross_num_heads if rdba_cross_num_heads > 0 else num_heads)
            if rdba_insert_layers is None and rdba_patch_pool_widths is None:
                self.use_legacy_rdbaformer = True
                self.rdbaformer = RDBAFormerBlock(
                    dim=embed_dim,
                    num_heads=rdba_heads,
                    zone_ratio=rdba_zone_ratio,
                    strip_kernel=rdba_strip_kernel,
                    aux_dilation=rdba_aux_dilation,
                    cross_num_heads=rdba_cross_heads,
                    cross_window_width=rdba_cross_window_width,
                    patch_pool_width=rdba_patch_pool_width,
                    patch_pool_widths=None,
                    legacy_patch_naming=True,
                    gate_reduction=rdba_gate_reduction,
                    drop_rate=rdba_drop_rate,
                    residual=rdba_residual,
                    use_rtl=rdba_use_rtl,
                    use_trizone=rdba_use_trizone,
                    use_cross=rdba_use_cross,
                    use_patch=rdba_use_patch,
                    use_gate=rdba_use_gate,
                )
            else:
                if rdba_insert_layers is None:
                    rdba_insert_layers = [depth]
                elif not isinstance(rdba_insert_layers, (list, tuple)):
                    rdba_insert_layers = [rdba_insert_layers]
                rdba_insert_layers = sorted({
                    max(1, min(depth, int(layer)))
                    for layer in rdba_insert_layers
                })
                self.rdba_insert_layers = set(rdba_insert_layers)
                self.rdbaformers = nn.ModuleDict({
                    str(layer):
                    RDBAFormerBlock(
                        dim=embed_dim,
                        num_heads=rdba_heads,
                        zone_ratio=rdba_zone_ratio,
                        strip_kernel=rdba_strip_kernel,
                        aux_dilation=rdba_aux_dilation,
                        cross_num_heads=rdba_cross_heads,
                        cross_window_width=rdba_cross_window_width,
                        patch_pool_width=rdba_patch_pool_width,
                        patch_pool_widths=rdba_patch_pool_widths,
                        gate_reduction=rdba_gate_reduction,
                        drop_rate=rdba_drop_rate,
                        residual=rdba_residual,
                        use_rtl=rdba_use_rtl,
                        use_trizone=rdba_use_trizone,
                        use_cross=rdba_use_cross,
                        use_patch=rdba_use_patch,
                        use_gate=rdba_use_gate,
                    )
                    for layer in rdba_insert_layers
                })
        if last_stage:
            self.out_channels = out_channels
            out_char_num = kwargs.get('out_char_num', self.feat_sz[1])
            self.stages = LastStage(
                embed_dim, out_channels, last_drop=0.1, out_char_num=out_char_num)
        if feat2d:
            self.stages = Feat2D()
        trunc_normal_(self.pos_embed, mean=0, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, mean=0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                zeros_(m.bias)
        if isinstance(m, nn.LayerNorm):
            zeros_(m.bias)
            ones_(m.weight)
        if isinstance(m, nn.Conv2d):
            kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed'}

    def _apply_rdbaformer(self, x, rdbaformer):
        if self.use_cls_token:
            prefix, tokens = x[:, :1, :], x[:, 1:, :]
        else:
            prefix, tokens = None, x

        b, n, c = tokens.shape
        h, w = self.feat_sz
        if n != h * w:
            return x

        feat = tokens.transpose(1, 2).reshape(b, c, h, w)
        feat = rdbaformer(feat)
        tokens = feat.flatten(2).transpose(1, 2).contiguous()
        if prefix is not None:
            tokens = torch.cat([prefix, tokens], dim=1)
        return tokens

    def forward(self, x):
        x = self.patch_embed(x)
        if self.use_cls_token:
            x = torch.concat([self.cls_token.tile([x.shape[0], 1, 1]), x], 1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for idx, blk in enumerate(self.blocks, start=1):
            x = blk(x)
            if (self.use_rdbaformer and not self.use_legacy_rdbaformer and
                    idx in self.rdba_insert_layers):
                x = self._apply_rdbaformer(x, self.rdbaformers[str(idx)])
        if self.use_rdbaformer and self.use_legacy_rdbaformer:
            x = self._apply_rdbaformer(x, self.rdbaformer)
        x = self.norm(x)
        if self.use_cls_token:
            x = x[:, 1:, :]
        if self.last_stage:
            x, sz = self.stages(x, self.feat_sz)
        if self.feat2d:
            x, sz = self.stages(x, self.feat_sz)
        return x
