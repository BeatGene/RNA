"""Code."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# from .linear import Linear_gaussian_init


class ScaledSiLU(nn.Module):
    """Define Class ScaledSiLU."""

    def __init__(self, inplace=False):
        """Run __init__ method."""
        # code.
        super(ScaledSiLU, self).__init__()
        self.inplace = inplace
        self.scale_factor = 1.6791767923989418

    def forward(self, inputs):
        """Run forward method."""
        # code.
        return F.silu(inputs, inplace=self.inplace) * self.scale_factor

    def extra_repr(self):
        """Run extra_repr method."""
        # code.
        str = 'scale_factor={}'.format(self.scale_factor)
        if self.inplace:
            str = str + ', inplace=True'
        return str


# Reference: https://github.com/facebookresearch/llama/blob/main/llama/model.py#L175
class ScaledSwiGLU(nn.Module):
    """Define Class ScaledSwiGLU."""

    def __init__(self, in_channels, out_channels, bias=True):
        """Run __init__ method."""
        # code.
        super(ScaledSwiGLU, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.w = torch.nn.Linear(in_channels, 2 * out_channels, bias=bias)
        self.act = ScaledSiLU()

    def forward(self, inputs):
        """Run forward method."""
        # code.
        w = self.w(inputs)
        w_1 = w.narrow(-1, 0, self.out_channels)
        w_1 = self.act(w_1)
        w_2 = w.narrow(-1, self.out_channels, self.out_channels)
        out = w_1 * w_2
        return out


# Reference: https://github.com/facebookresearch/llama/blob/main/llama/model.py#L175
class SwiGLU(nn.Module):
    """Define Class SwiGLU."""

    def __init__(self, in_channels, out_channels, bias=True):
        """Run __init__ method."""
        # code.
        super(SwiGLU, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.w = torch.nn.Linear(in_channels, 2 * out_channels, bias=bias)
        self.act = torch.nn.SiLU()

    def forward(self, inputs):
        """Run forward method."""
        # code.
        w = self.w(inputs)
        w_1 = w.narrow(-1, 0, self.out_channels)
        w_1 = self.act(w_1)
        w_2 = w.narrow(-1, self.out_channels, self.out_channels)
        out = w_1 * w_2
        return out


class SmoothLeakyReLU(torch.nn.Module):
    """Define Class SmoothLeakyReLU."""

    def __init__(self, negative_slope=0.2):
        """Run __init__ method."""
        # code.
        super().__init__()
        self.alpha = negative_slope

    def forward(self, x):
        """Run forward method."""
        # code.
        x1 = ((1 + self.alpha) / 2) * x
        x2 = ((1 - self.alpha) / 2) * x * (2 * torch.sigmoid(x) - 1)
        return x1 + x2

    def extra_repr(self):
        """Run extra_repr method."""
        # code.
        return 'negative_slope={}'.format(self.alpha)


class ScaledSmoothLeakyReLU(torch.nn.Module):
    """Define Class ScaledSmoothLeakyReLU."""

    def __init__(self):
        """Run __init__ method."""
        # code.
        super().__init__()
        self.act = SmoothLeakyReLU(0.2)
        self.scale_factor = 1.531320475574866

    def forward(self, x):
        """Run forward method."""
        # code.
        return self.act(x) * self.scale_factor

    def extra_repr(self):
        """Run extra_repr method."""
        # code.
        return 'negative_slope={}, scale_factor={}'.format(self.act.alpha, self.scale_factor)


class ScaledSigmoid(torch.nn.Module):
    """Define Class ScaledSigmoid."""

    def __init__(self):
        """Run __init__ method."""
        # code.
        super().__init__()
        self.scale_factor = 1.8467055342154763

    def forward(self, x):
        """Run forward method."""
        # code.
        return torch.sigmoid(x) * self.scale_factor


class GateActivation(torch.nn.Module):
    """Define Class GateActivation."""

    def __init__(self, lmax, mmax, num_channels):
        """Run __init__ method."""
        # code.
        super().__init__()

        self.lmax = lmax
        self.mmax = mmax
        self.num_channels = num_channels

        # compute `expand_index` based on `lmax` and `mmax`
        num_components = 0
        for l in range(1, self.lmax + 1):
            num_m_components = min((2 * l + 1), (2 * self.mmax + 1))
            num_components = num_components + num_m_components
        expand_index = torch.zeros([num_components]).long()
        start_idx = 0
        for l in range(1, self.lmax + 1):
            length = min((2 * l + 1), (2 * self.mmax + 1))
            expand_index[start_idx: (start_idx + length)] = (l - 1)
            start_idx = start_idx + length
        self.register_buffer('expand_index', expand_index)

        self.scalar_act = torch.nn.SiLU()  # SwiGLU(self.num_channels, self.num_channels)  # #
        self.gate_act = torch.nn.Sigmoid()  # torch.nn.SiLU() # #

    def forward(self, gating_scalars, input_tensors):
        """Run forward method."""
        # code.
        '''
            `gating_scalars`: shape [N, lmax * num_channels]
            `input_tensors`: shape  [N, (lmax + 1) ** 2, num_channels]
        '''

        gating_scalars = self.gate_act(gating_scalars)
        gating_scalars = gating_scalars.reshape(gating_scalars.shape[0], self.lmax, self.num_channels)
        gating_scalars = torch.index_select(gating_scalars, dim=1, index=self.expand_index)

        input_tensors_scalars = input_tensors.narrow(1, 0, 1)
        input_tensors_scalars = self.scalar_act(input_tensors_scalars)

        input_tensors_vectors = input_tensors.narrow(1, 1, input_tensors.shape[1] - 1)
        input_tensors_vectors = input_tensors_vectors * gating_scalars

        output_tensors = torch.cat((input_tensors_scalars, input_tensors_vectors), dim=1)

        return output_tensors


class S2Activation(torch.nn.Module):
    """Define Class S2Activation."""

    '''
        Assume we only have one resolution
    '''

    # Cap each temporary spherical grid at 64 MiB in BF16 or 128 MiB in FP32.
    _MAX_GRID_ELEMENTS = 32 * 1024 * 1024

    def __init__(self, lmax, mmax):
        """Run __init__ method."""
        # code.
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.act = torch.nn.SiLU()

    def _activate_grid(self, inputs, to_grid_mat, from_grid_mat):
        x_grid = torch.einsum("bai, zic -> zbac", to_grid_mat, inputs)
        x_grid = self.act(x_grid)
        return torch.einsum("bai, zbac -> zic", from_grid_mat, x_grid)

    def forward(self, inputs, SO3_grid):
        grid = SO3_grid[self.lmax][self.mmax]
        to_grid_mat = grid.get_to_grid_mat(device=None)
        from_grid_mat = grid.get_from_grid_mat(device=None)
        elements_per_row = to_grid_mat.size(0) * to_grid_mat.size(1) * inputs.size(-1)
        rows_per_chunk = max(1, self._MAX_GRID_ELEMENTS // elements_per_row)
        if inputs.size(0) <= rows_per_chunk:
            return self._activate_grid(inputs, to_grid_mat, from_grid_mat)

        # Rows are independent in this activation. Recompute each chunk's grid
        # during backward so the full set of temporary grids is never retained.
        outputs = []
        for chunk in inputs.split(rows_per_chunk, dim=0):
            if torch.is_grad_enabled() and chunk.requires_grad:
                output = checkpoint(self._activate_grid, chunk, to_grid_mat, from_grid_mat,
                                    use_reentrant=False, preserve_rng_state=False)
            else:
                output = self._activate_grid(chunk, to_grid_mat, from_grid_mat)
            outputs.append(output)
        return torch.cat(outputs, dim=0)


class SeparableS2Activation(torch.nn.Module):
    """Define Class SeparableS2Activation."""

    def __init__(self, lmax, mmax):
        """Run __init__ method."""
        # code.
        super().__init__()

        self.lmax = lmax
        self.mmax = mmax

        self.scalar_act = torch.nn.SiLU()
        self.s2_act = S2Activation(self.lmax, self.mmax)

    def forward(self, input_scalars, input_tensors, SO3_grid):
        """Run forward method."""
        # code.
        output_scalars = self.scalar_act(input_scalars)
        output_scalars = output_scalars.reshape(output_scalars.shape[0], 1, output_scalars.shape[-1])
        output_tensors = self.s2_act(input_tensors, SO3_grid)
        outputs = torch.cat(
            (output_scalars, output_tensors.narrow(1, 1, output_tensors.shape[1] - 1)),
            dim=1
        )
        return outputs
