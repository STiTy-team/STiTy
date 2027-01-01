import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _glob_ln(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(1, channels, eps=1e-8)


class LayerNormalization4D(nn.Module):
    def __init__(self, input_dimension: tuple[int, int], eps: float = 1e-5):
        super().__init__()
        param_size = [1, input_dimension[0], 1, input_dimension[1]]
        self.dim = (1, 3) if param_size[-1] > 1 else (1,)
        self.gamma = nn.Parameter(torch.ones(*param_size, dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros(*param_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=self.dim, keepdim=True)
        std = torch.sqrt(x.var(dim=self.dim, unbiased=False, keepdim=True) + self.eps)
        return ((x - mu) / std) * self.gamma + self.beta


class ConvNormAct(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            n_in, n_out, k_size, stride=stride, padding=(k_size - 1) // 2, bias=True, groups=groups
        )
        self.norm = _glob_ln(n_out)
        self.act = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ConvNorm(nn.Module):
    def __init__(
        self, n_in: int, n_out: int, k_size: int, stride: int = 1, groups: int = 1, bias: bool = True
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            n_in, n_out, k_size, stride=stride, padding=(k_size - 1) // 2, bias=bias, groups=groups
        )
        self.norm = _glob_ln(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))


class ATTConvActNorm(nn.Module):
    def __init__(
        self,
        in_chan: int = 1,
        out_chan: int = 1,
        kernel_size: int = -1,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        padding: int | str | None = None,
        n_freqs: int = -1,
        bias: bool = True,
        is2d: bool = False,
    ):
        super().__init__()
        pad = (0 if stride > 1 else "same") if padding is None else padding
        if kernel_size > 0:
            conv_cls = nn.Conv2d if is2d else nn.Conv1d
            self.conv = conv_cls(
                in_channels=in_chan,
                out_channels=out_chan,
                kernel_size=kernel_size,
                stride=stride,
                padding=pad,
                dilation=dilation,
                groups=groups,
                bias=bias,
            )
        else:
            self.conv = nn.Identity()
        self.act = nn.PReLU()
        self.norm = LayerNormalization4D((out_chan, n_freqs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.act(self.conv(x)))


class DilatedConvNorm(nn.Module):
    def __init__(self, n_in: int, n_out: int, k_size: int, stride: int = 1, d: int = 1, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            n_in,
            n_out,
            k_size,
            stride=stride,
            dilation=d,
            padding=((k_size - 1) // 2) * d,
            groups=groups,
        )
        self.norm = _glob_ln(n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x))


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, drop: float = 0.1):
        super().__init__()
        self.fc1 = ConvNorm(in_features, hidden_size, 1, bias=False)
        self.dwconv = nn.Conv1d(hidden_size, hidden_size, 5, 1, 2, bias=True, groups=hidden_size)
        self.act = nn.ReLU()
        self.fc2 = ConvNorm(hidden_size, in_features, 1, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class InjectionMultiSum(nn.Module):
    def __init__(self, inp: int, oup: int, kernel: int = 1):
        super().__init__()
        groups = inp if inp == oup else 1
        self.local_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_embedding = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.global_act = ConvNorm(inp, oup, kernel, groups=groups, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x_l: torch.Tensor, x_g: torch.Tensor) -> torch.Tensor:
        t = x_l.shape[2]
        local_feat = self.local_embedding(x_l)
        sig_act = F.interpolate(self.act(self.global_act(x_g)), size=t, mode="nearest")
        global_feat = F.interpolate(self.global_embedding(x_g), size=t, mode="nearest")
        return local_feat * sig_act + global_feat


class UConvBlock(nn.Module):
    def __init__(self, out_channels: int = 128, in_channels: int = 512, upsampling_depth: int = 4):
        super().__init__()
        self.proj_1x1 = ConvNormAct(out_channels, in_channels, 1, stride=1, groups=1)
        self.depth = upsampling_depth
        self.spp_dw = nn.ModuleList(
            [DilatedConvNorm(in_channels, in_channels, k_size=5, stride=1, groups=in_channels, d=1)]
            + [
                DilatedConvNorm(in_channels, in_channels, k_size=5, stride=2, groups=in_channels, d=1)
                for _ in range(1, upsampling_depth)
            ]
        )
        self.loc_glo_fus = nn.ModuleList([InjectionMultiSum(in_channels, in_channels) for _ in range(upsampling_depth)])
        self.res_conv = nn.Conv1d(in_channels, out_channels, 1)
        self.globalatt = Mlp(in_channels, in_channels, drop=0.1)
        self.last_layer = nn.ModuleList(
            [InjectionMultiSum(in_channels, in_channels, 5) for _ in range(self.depth - 1)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        output = [self.spp_dw[0](self.proj_1x1(x))]
        for k in range(1, self.depth):
            output.append(self.spp_dw[k](output[-1]))
        target_len = output[-1].shape[-1]
        global_f = torch.zeros_like(output[-1])
        for fea in output:
            global_f = global_f + F.adaptive_avg_pool1d(fea, output_size=target_len)
        global_f = self.globalatt(global_f)
        x_fused = [self.loc_glo_fus[idx](output[idx], global_f) for idx in range(self.depth)]
        expanded = None
        for i in range(self.depth - 2, -1, -1):
            if i == self.depth - 2:
                expanded = self.last_layer[i](x_fused[i], x_fused[i - 1])
            else:
                expanded = self.last_layer[i](x_fused[i], expanded)
        return self.res_conv(expanded) + residual


class MultiHeadSelfAttention2D(nn.Module):
    def __init__(
        self,
        in_chan: int,
        n_freqs: int,
        n_head: int = 4,
        hid_chan: int = 4,
        dim: int = 4,
    ):
        super().__init__()
        self.in_chan = in_chan
        self.n_head = n_head
        self.dim = dim
        self.Queries = nn.ModuleList(
            [ATTConvActNorm(in_chan, hid_chan, 1, n_freqs=n_freqs, is2d=True) for _ in range(n_head)]
        )
        self.Keys = nn.ModuleList(
            [ATTConvActNorm(in_chan, hid_chan, 1, n_freqs=n_freqs, is2d=True) for _ in range(n_head)]
        )
        self.Values = nn.ModuleList(
            [ATTConvActNorm(in_chan, in_chan // n_head, 1, n_freqs=n_freqs, is2d=True) for _ in range(n_head)]
        )
        self.attn_concat_proj = ATTConvActNorm(in_chan, in_chan, 1, n_freqs=n_freqs, is2d=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        batch_size, _, time, freq = x.size()
        residual = x
        q = torch.cat([mod(x) for mod in self.Queries], dim=0).transpose(1, 2).flatten(start_dim=2)
        k = torch.cat([mod(x) for mod in self.Keys], dim=0).transpose(1, 2).flatten(start_dim=2)
        v = torch.cat([mod(x) for mod in self.Values], dim=0).transpose(1, 2)
        old_shape = v.shape
        v = v.flatten(start_dim=2)
        attn = F.softmax(torch.matmul(q, k.transpose(1, 2)) / (q.shape[-1] ** 0.5), dim=2)
        v = torch.matmul(attn, v).reshape(old_shape).transpose(1, 2)
        emb_dim = v.shape[1]
        x = v.view(self.n_head, batch_size, emb_dim, time, freq).transpose(0, 1).contiguous()
        x = self.attn_concat_proj(x.view(batch_size, self.n_head * emb_dim, time, freq)) + residual
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()
        return x


class Recurrent(nn.Module):
    def __init__(
        self,
        out_channels: int = 128,
        in_channels: int = 256,
        nband: int = 67,
        upsampling_depth: int = 5,
        n_head: int = 4,
        att_hid_chan: int = 4,
        _iter: int = 8,
    ):
        super().__init__()
        self.nband = nband
        self.freq_path = nn.ModuleList(
            [
                UConvBlock(out_channels, in_channels, upsampling_depth),
                MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, dim=4),
                LayerNormalization4D((out_channels, 1)),
            ]
        )
        self.frame_path = nn.ModuleList(
            [
                UConvBlock(out_channels, in_channels, upsampling_depth),
                MultiHeadSelfAttention2D(out_channels, 1, n_head=n_head, hid_chan=att_hid_chan, dim=4),
                LayerNormalization4D((out_channels, 1)),
            ]
        )
        self.iter = _iter
        self.concat_block = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, 1, groups=out_channels), nn.PReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, nband, n, t = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        mixture = x
        for i in range(self.iter):
            inp = x if i == 0 else self.concat_block(mixture + x)
            x = self._freq_time(inp, b, nband, n, t)
        return x.permute(0, 2, 1, 3).contiguous()

    def _freq_time(self, x: torch.Tensor, b: int, nband: int, n: int, t: int) -> torch.Tensor:
        res1 = x
        f_in = x.permute(0, 3, 1, 2).contiguous().view(b * t, n, nband)
        freq = self.freq_path[0](f_in).view(b, t, n, nband).permute(0, 2, 1, 3).contiguous()
        freq = self.freq_path[2](self.freq_path[1](freq)).permute(0, 1, 3, 2).contiguous()
        x = freq + res1
        res2 = x
        t_in = x.permute(0, 2, 1, 3).contiguous().view(b * nband, n, t)
        frame = self.frame_path[0](t_in).view(b, nband, n, t).permute(0, 2, 1, 3).contiguous()
        frame = self.frame_path[2](self.frame_path[1](frame))
        return frame + res2


class TigerNet(nn.Module):
    def __init__(
        self,
        out_channels: int = 128,
        in_channels: int = 256,
        num_blocks: int = 8,
        upsampling_depth: int = 5,
        att_n_head: int = 4,
        att_hid_chan: int = 4,
        win: int = 640,
        stride: int = 160,
        num_sources: int = 2,
        sample_rate: int = 16000,
        **_,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.win = win
        self.stride = stride
        self.enc_dim = win // 2 + 1
        self.feature_dim = out_channels
        self.num_output = num_sources
        self.eps = torch.finfo(torch.float32).eps

        bw25 = int(np.floor(25 / (sample_rate / 2.0) * self.enc_dim))
        bw100 = int(np.floor(100 / (sample_rate / 2.0) * self.enc_dim))
        bw250 = int(np.floor(250 / (sample_rate / 2.0) * self.enc_dim))
        bw500 = int(np.floor(500 / (sample_rate / 2.0) * self.enc_dim))
        self.band_width = [bw25] * 40 + [bw100] * 10 + [bw250] * 8 + [bw500] * 8
        self.band_width.append(int(self.enc_dim - sum(self.band_width)))
        self.nband = len(self.band_width)

        self.BN = nn.ModuleList(
            [
                nn.Sequential(
                    nn.GroupNorm(1, bw * 2, self.eps),
                    nn.Conv1d(bw * 2, self.feature_dim, 1),
                )
                for bw in self.band_width
            ]
        )
        self.separator = Recurrent(
            self.feature_dim, in_channels, self.nband, upsampling_depth, att_n_head, att_hid_chan, num_blocks
        )
        self.mask = nn.ModuleList(
            [
                nn.Sequential(
                    nn.PReLU(),
                    nn.Conv1d(self.feature_dim, bw * 4 * num_sources, 1, groups=num_sources),
                )
                for bw in self.band_width
            ]
        )

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 1:
            audio = audio.unsqueeze(0).unsqueeze(1)
        elif audio.ndim == 2:
            audio = audio.unsqueeze(1)
        batch_size, nch, nsample = audio.shape
        flat = audio.view(batch_size * nch, -1)
        window = torch.hann_window(self.win, device=flat.device, dtype=flat.dtype)
        spec = torch.stft(flat, n_fft=self.win, hop_length=self.stride, window=window, return_complex=True)
        spec_ri = torch.stack([spec.real, spec.imag], 1)

        sub_ri, sub_spec = [], []
        idx = 0
        for bw in self.band_width:
            sub_ri.append(spec_ri[:, :, idx : idx + bw].contiguous())
            sub_spec.append(spec[:, idx : idx + bw])
            idx += bw

        feats = torch.stack(
            [self.BN[i](sub_ri[i].view(batch_size * nch, self.band_width[i] * 2, -1)) for i in range(self.nband)],
            1,
        )
        sep = self.separator(feats.view(batch_size * nch, self.nband, self.feature_dim, -1)).view(
            batch_size * nch, self.nband, self.feature_dim, -1
        )

        out_bands = []
        for i in range(self.nband):
            raw = self.mask[i](sep[:, i]).view(batch_size * nch, 2, 2, self.num_output, self.band_width[i], -1)
            mask = raw[:, 0] * torch.sigmoid(raw[:, 1])
            mr, mi = mask[:, 0], mask[:, 1]
            mr = mr - (mr.sum(1, keepdim=True) - 1.0) / self.num_output
            mi = mi - mi.sum(1, keepdim=True) / self.num_output
            sr_i = sub_spec[i].real.unsqueeze(1)
            si_i = sub_spec[i].imag.unsqueeze(1)
            out_bands.append(torch.complex(sr_i * mr - si_i * mi, sr_i * mi + si_i * mr))
        full = torch.cat(out_bands, 2)
        wav = torch.istft(
            full.view(batch_size * nch * self.num_output, self.enc_dim, -1),
            n_fft=self.win,
            hop_length=self.stride,
            window=window,
            length=nsample,
        )
        return wav.view(batch_size * nch, self.num_output, -1)
