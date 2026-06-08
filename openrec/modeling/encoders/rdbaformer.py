import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        act=True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU() if act else None

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x


class WidthSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads=4,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 window_width=None):
        super().__init__()
        assert dim % num_heads == 0, (
            f'dim={dim} must be divisible by num_heads={num_heads}')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.window_width = window_width

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _local_mask(self, width, device):
        if self.window_width is None or self.window_width <= 0:
            return None
        radius = self.window_width // 2
        idx = torch.arange(width, device=device)
        dist = (idx[:, None] - idx[None, :]).abs()
        return dist > radius

    def forward(self, x):
        b, c, h, w = x.shape
        seq = x.mean(dim=2).transpose(1, 2)

        qkv = self.qkv(seq)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(b, w, self.num_heads,
                      self.head_dim).transpose(1, 2)
        k = k.reshape(b, w, self.num_heads,
                      self.head_dim).transpose(1, 2)
        v = v.reshape(b, w, self.num_heads,
                      self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask = self._local_mask(w, attn.device)
        if mask is not None:
            attn = attn.masked_fill(mask[None, None, :, :], -1e4)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, w, c)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out.transpose(1, 2).unsqueeze(2).expand(-1, -1, h, -1)


class WidthCrossAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads=4,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 window_width=None):
        super().__init__()
        assert dim % num_heads == 0, (
            f'dim={dim} must be divisible by num_heads={num_heads}')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.window_width = window_width

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _local_mask(self, width, device):
        if self.window_width is None or self.window_width <= 0:
            return None
        radius = self.window_width // 2
        idx = torch.arange(width, device=device)
        dist = (idx[:, None] - idx[None, :]).abs()
        return dist > radius

    def forward(self, aux, mid):
        b, c, h_aux, w = aux.shape
        if w != mid.shape[3]:
            raise ValueError(f'width mismatch: aux={w}, mid={mid.shape[3]}')

        q_seq = aux.mean(dim=2).transpose(1, 2)
        kv_seq = mid.mean(dim=2).transpose(1, 2)
        q = self.q(q_seq)
        k, v = self.kv(kv_seq).chunk(2, dim=-1)
        q = q.reshape(b, w, self.num_heads,
                      self.head_dim).transpose(1, 2)
        k = k.reshape(b, w, self.num_heads,
                      self.head_dim).transpose(1, 2)
        v = v.reshape(b, w, self.num_heads,
                      self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask = self._local_mask(w, attn.device)
        if mask is not None:
            attn = attn.masked_fill(mask[None, None, :, :], -1e4)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(b, w, c)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out.transpose(1, 2).unsqueeze(2).expand(-1, -1, h_aux, -1)


def _safe_split_heights(h, zone_ratio):
    if len(zone_ratio) != 3:
        raise ValueError(f'zone_ratio must have 3 elements, got {zone_ratio}')
    if h < 3:
        return 0, h, 0

    top = max(1, int(round(h * zone_ratio[0])))
    bottom = max(1, int(round(h * zone_ratio[2])))
    mid = h - top - bottom

    if mid < 1:
        need = 1 - mid
        mid = 1
        for _ in range(need):
            if top >= bottom and top > 1:
                top -= 1
            elif bottom > 1:
                bottom -= 1

    total = top + mid + bottom
    if total > h:
        diff = total - h
        for _ in range(diff):
            if top >= bottom and top > 1:
                top -= 1
            elif bottom > 1:
                bottom -= 1
            else:
                mid = max(1, mid - 1)
    elif total < h:
        mid += h - total

    return top, mid, bottom


class RDBAFormerBlock(nn.Module):

    def __init__(
        self,
        dim,
        num_heads=4,
        zone_ratio=(0.25, 0.50, 0.25),
        strip_kernel=5,
        aux_dilation=2,
        cross_num_heads=4,
        cross_window_width=9,
        patch_pool_width=4,
        patch_pool_widths=None,
        legacy_patch_naming=False,
        gate_reduction=4,
        drop_rate=0.1,
        residual=True,
        use_rtl=True,
        use_trizone=True,
        use_cross=True,
        use_patch=True,
        use_gate=True,
    ):
        super().__init__()
        self.zone_ratio = zone_ratio
        self.residual = residual
        self.use_rtl = use_rtl
        self.use_trizone = use_trizone
        self.use_cross = use_cross
        self.use_patch = use_patch
        self.use_gate = use_gate
        if patch_pool_widths is None:
            patch_pool_widths = [patch_pool_width]
        elif not isinstance(patch_pool_widths, (list, tuple)):
            patch_pool_widths = [patch_pool_widths]
        self.patch_pool_widths = [max(1, int(w)) for w in patch_pool_widths]
        self.legacy_patch_naming = bool(legacy_patch_naming and
                                        len(self.patch_pool_widths) == 1)

        self.rtl_shared = ConvBNAct(dim, dim, kernel_size=3, padding=1)
        self.rtl_fuse = ConvBNAct(dim * 2, dim, kernel_size=1, act=False)

        strip_k = max(3, int(strip_kernel))
        if strip_k % 2 == 0:
            strip_k += 1
        self.mid_dw = ConvBNAct(
            dim,
            dim,
            kernel_size=(1, strip_k),
            padding=(0, strip_k // 2),
            groups=dim,
        )
        self.mid_pw = ConvBNAct(dim, dim, kernel_size=1, act=False)
        self.mid_attn = WidthSelfAttention(dim, num_heads=num_heads)

        self.aux_conv3 = ConvBNAct(dim, dim, kernel_size=3, padding=1)
        self.aux_dil = ConvBNAct(
            dim,
            dim,
            kernel_size=3,
            padding=aux_dilation,
            dilation=aux_dilation,
            act=False,
        )

        self.cross_top = WidthCrossAttention(
            dim, num_heads=cross_num_heads, window_width=cross_window_width)
        self.cross_bottom = WidthCrossAttention(
            dim, num_heads=cross_num_heads, window_width=cross_window_width)

        if self.legacy_patch_naming:
            width = self.patch_pool_widths[0]
            if width > 1:
                self.patch_pool = nn.AvgPool2d(
                    kernel_size=(1, width),
                    stride=(1, width),
                    ceil_mode=True,
                )
            else:
                self.patch_pool = nn.Identity()
            self.patch_conv = nn.Sequential(
                ConvBNAct(dim, dim, kernel_size=3, padding=1),
                ConvBNAct(dim, dim, kernel_size=1, act=False),
            )
        else:
            self.patch_pools = nn.ModuleList()
            self.patch_convs = nn.ModuleList()
            for width in self.patch_pool_widths:
                if width > 1:
                    pool = nn.AvgPool2d(
                        kernel_size=(1, width),
                        stride=(1, width),
                        ceil_mode=True,
                    )
                else:
                    pool = nn.Identity()
                self.patch_pools.append(pool)
                self.patch_convs.append(
                    nn.Sequential(
                        ConvBNAct(dim, dim, kernel_size=3, padding=1),
                        ConvBNAct(dim, dim, kernel_size=1, act=False),
                    ))

        self.num_gate_branches = (
            int(self.use_rtl) + int(self.use_trizone) + int(self.use_cross) +
            (len(self.patch_pool_widths) if self.use_patch else 0))

        if self.use_gate and self.num_gate_branches > 0:
            hidden = max(dim // gate_reduction, 8)
            self.gate_mlp = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, self.num_gate_branches),
            )
        else:
            self.gate_mlp = None

        self.out_proj = ConvBNAct(dim, dim, kernel_size=1, act=False)
        self.drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()

    def _branch_rtl(self, x):
        x_rev = torch.flip(x, dims=[3])
        fwd = self.rtl_shared(x)
        rev = torch.flip(self.rtl_shared(x_rev), dims=[3])
        return self.rtl_fuse(torch.cat([fwd, rev], dim=1))

    def _branch_trizone(self, x):
        _, _, h, _ = x.shape
        top_h, mid_h, bottom_h = _safe_split_heights(h, self.zone_ratio)

        top = x[:, :, :top_h, :] if top_h > 0 else x[:, :, :0, :]
        mid = x[:, :, top_h:top_h + mid_h, :]
        bottom = x[:, :, top_h + mid_h:, :] if bottom_h > 0 else x[:, :, :0, :]

        mid_feat = self.mid_pw(self.mid_dw(mid))
        mid_feat = mid_feat + self.mid_attn(mid_feat)

        if top_h > 0:
            top_feat = self.aux_conv3(top) + self.aux_dil(top)
        else:
            top_feat = top
        if bottom_h > 0:
            bottom_feat = self.aux_conv3(bottom) + self.aux_dil(bottom)
        else:
            bottom_feat = bottom

        zone_feat = torch.cat([top_feat, mid_feat, bottom_feat], dim=2)
        return zone_feat, top_feat, mid_feat, bottom_feat

    def _branch_cross(self, top_feat, mid_feat, bottom_feat):
        if top_feat.shape[2] > 0:
            top_cross = self.cross_top(top_feat, mid_feat)
        else:
            top_cross = top_feat
        if bottom_feat.shape[2] > 0:
            bottom_cross = self.cross_bottom(bottom_feat, mid_feat)
        else:
            bottom_cross = bottom_feat

        cross_mid = torch.zeros_like(mid_feat)
        return torch.cat([top_cross, cross_mid, bottom_cross], dim=2)

    def _branch_patch(self, x, patch_pool, patch_conv):
        h, w = x.shape[2:]
        p = patch_pool(x)
        p = patch_conv(p)
        if p.shape[2] != h or p.shape[3] != w:
            p = F.interpolate(p,
                              size=[h, w],
                              mode='bilinear',
                              align_corners=False)
        return p

    def forward(self, x):
        shortcut = x
        b = x.shape[0]

        branches = []

        if self.use_rtl:
            branches.append(self._branch_rtl(x))

        zone_feat = top_feat = mid_feat = bottom_feat = None
        if self.use_trizone or self.use_cross:
            zone_feat, top_feat, mid_feat, bottom_feat = self._branch_trizone(x)

        if self.use_trizone:
            branches.append(zone_feat)

        if self.use_cross:
            branches.append(self._branch_cross(top_feat, mid_feat, bottom_feat))

        if self.use_patch:
            if self.legacy_patch_naming:
                branches.append(
                    self._branch_patch(x, self.patch_pool, self.patch_conv))
            else:
                branches.extend([
                    self._branch_patch(x, pool, conv)
                    for pool, conv in zip(self.patch_pools, self.patch_convs)
                ])

        if not branches:
            out = shortcut
        elif self.gate_mlp is None:
            out = sum(branches) / len(branches)
        else:
            gates = F.softmax(self.gate_mlp(x.mean(dim=[2, 3])), dim=-1)
            out = torch.zeros_like(branches[0])
            for idx, branch in enumerate(branches):
                out = out + gates[:, idx].reshape(b, 1, 1, 1) * branch

        out = self.out_proj(out)
        out = self.drop(out)
        if self.residual:
            out = out + shortcut
        return out


def fit_num_heads(dim, preferred):
    preferred = max(1, int(preferred))
    for h in range(preferred, 0, -1):
        if dim % h == 0:
            return h
    return 1
