"""Choose the forward entry point for kernels with optional backward state."""

import torch


def run_kernel_function(function: type[torch.autograd.Function], *args):
    # no_grad disables reverse AD only. Function.apply also handles dual tensors and torch.func transforms.
    if (
        not torch.is_grad_enabled()
        and torch.autograd.forward_ad._current_level < 0
        and not torch._C._are_functorch_transforms_active()
    ):
        return function.forward(None, *args)
    return function.apply(*args)
