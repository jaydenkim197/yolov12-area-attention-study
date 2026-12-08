"""Learn one bias-free projected-key pooling scorer per P4 AAttn module."""

from types import MethodType

import torch

from cross_area_attention import _append_image_representatives, install_cross_area


def attention_pool_weights(module, projected_key):
    """Return one normalized weight per token in each independent area."""
    return torch.softmax(projected_key @ module.pool_query, dim=-1)


def _append_attention_representatives(self, key, value, batch, areas):
    _, tokens, channels = key.shape
    residual_weights = (attention_pool_weights(self, key) - 1 / tokens).unsqueeze(1)

    def append(projected):
        # Keep the zero-initialized scorer exactly on the AvgPool path while
        # preserving the gradient of the weighted reduction.
        regions = projected.reshape(batch, areas, tokens, channels)
        mean = regions.mean(dim=2)
        correction = torch.bmm(residual_weights, projected).reshape(batch, areas, channels)
        representatives = mean + correction
        return _append_image_representatives(regions, representatives)

    return append(key), append(value)


def install_attention_pooling(p4_modules):
    """Add one scorer per P4 module, initially giving uniform area weights."""
    p4_modules = tuple(p4_modules)
    if len(p4_modules) != 4 or any(module.area != 4 for module in p4_modules):
        raise ValueError("Expected the four P4 AAttn modules with L=4")
    if any(hasattr(module, "pool_query") for module in p4_modules):
        raise ValueError("Attention Pooling is already installed")

    queries = []
    for module in p4_modules:
        reference = next(module.parameters())
        channels = module.num_heads * module.head_dim
        module.register_parameter("pool_query", torch.nn.Parameter(reference.new_zeros(channels)))
        module._cross_area_attention_pool = MethodType(_append_attention_representatives, module)
        queries.append(module.pool_query)
    install_cross_area(p4_modules, "attention")
    return tuple(queries)
