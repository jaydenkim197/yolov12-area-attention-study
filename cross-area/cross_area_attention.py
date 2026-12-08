"""Explicit FP32 Cross-Area Attention for the pinned YOLOv12-N P4 modules."""

from types import MethodType

import torch


TOKEN_COUNT_GRIDS = {1: (1, 1), 2: (1, 2), 4: (2, 2), 8: (2, 4), 16: (2, 8)}
TOKEN_COUNT_MODES = {1: "avg", 2: "spatial_avg_2", 4: "spatial_avg", 8: "spatial_avg_8", 16: "spatial_avg_16"}
_SPATIAL_AVG_GRIDS = {mode: TOKEN_COUNT_GRIDS[count] for count, mode in TOKEN_COUNT_MODES.items() if count > 1}


def _append_image_representatives(regions, representatives):
    batch, areas, tokens, channels = regions.shape
    all_regions = representatives.unsqueeze(1).expand(-1, areas, -1, -1)
    return torch.cat((regions, all_regions), dim=2).reshape(
        batch * areas, tokens + representatives.shape[1], channels
    )


def _append_representatives(projected, batch, areas, pooling, *, height=None, width=None):
    _, tokens, channels = projected.shape
    regions = projected.reshape(batch, areas, tokens, channels)
    if pooling == "avg":
        representatives = regions.mean(dim=2)
    elif pooling in _SPATIAL_AVG_GRIDS:
        grid_rows, grid_columns = _SPATIAL_AVG_GRIDS[pooling]
        if (
            height is None or width is None or min(height, width) <= 0
            or height % (grid_rows * areas) or width % grid_columns
            or height * width != tokens * areas
        ):
            raise ValueError(
                f"Spatial AvgPool grid {grid_rows}x{grid_columns} requires equal rectangular cells "
                f"in {areas} row strips of a {height}x{width} feature map"
            )
        cell_height = height // (areas * grid_rows)
        cell_width = width // grid_columns
        # Preserve rows and columns until reduction, then order cells from
        # left to right within each row of each original area.
        representatives = regions.reshape(
            batch, areas, grid_rows, cell_height, grid_columns, cell_width, channels
        ).mean(dim=(3, 5)).reshape(batch, areas * grid_rows * grid_columns, channels)
    else:
        representatives = regions.amax(dim=2)
    return _append_image_representatives(regions, representatives)


def cross_area_forward(self, x):
    """Run the author FP32 math and optionally append regional K and V."""
    batch, channels, height, width = x.shape
    areas = self.area
    tokens = height * width
    if areas != 4 or tokens % areas:
        raise ValueError(f"Cross-Area P4 requires four equal regions, got {height}x{width} and L={areas}")
    if x.dtype != torch.float32:
        raise ValueError("Cross-Area pilot requires FP32 input")
    local_tokens = tokens // areas
    region_batch = batch * areas

    # Preserve the author's spatial ordering and full-map positional branch.
    qk = self.qk(x).flatten(2).transpose(1, 2)
    qk = qk.reshape(region_batch, local_tokens, 2 * channels)
    value_map = self.v(x)
    position = self.pe(value_map)
    value = value_map.flatten(2).transpose(1, 2)
    value = value.reshape(region_batch, local_tokens, channels)
    query, key = qk.split([channels, channels], dim=2)

    # Project first. Pooling K and V before their projections would change
    # the MaxPool arm. Each area receives all representatives of the image.
    key_pooling, value_pooling = self._cross_area_pooling
    if key_pooling == "attention":
        key, value = self._cross_area_attention_pool(key, value, batch, areas)
    elif key_pooling != "none":
        key = _append_representatives(key, batch, areas, key_pooling, height=height, width=width)
        value = _append_representatives(value, batch, areas, value_pooling, height=height, width=width)
    key_tokens = key.shape[1]

    query = query.transpose(1, 2).view(region_batch, self.num_heads, self.head_dim, local_tokens)
    key = key.transpose(1, 2).view(region_batch, self.num_heads, self.head_dim, key_tokens)
    value = value.transpose(1, 2).view(region_batch, self.num_heads, self.head_dim, key_tokens)
    scores = (query.transpose(-2, -1) @ key) * (self.head_dim ** -0.5)
    max_score = scores.max(dim=-1, keepdim=True).values
    weights = torch.exp(scores - max_score)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    output = value @ weights.transpose(-2, -1)
    output = output.permute(0, 3, 1, 2).reshape(batch, height, width, channels)
    return self.proj(output.permute(0, 3, 1, 2) + position)


def install_cross_area(p4_modules, pooling="none"):
    """Patch only the provided P4 instances without adding parameters."""
    set_pooling(p4_modules, pooling)
    for module in p4_modules:
        module.forward = MethodType(cross_area_forward, module)


def set_pooling(p4_modules, pooling, *, value_pooling=None):
    """Set paired K/V reductions, optionally varying one for diagnosis."""
    value_pooling = pooling if value_pooling is None else value_pooling
    choices = ("none", "avg", "max", "attention", *_SPATIAL_AVG_GRIDS)
    if (
        pooling not in choices or value_pooling not in choices
        or (pooling == "none") != (value_pooling == "none")
        or (pooling != value_pooling and (pooling in _SPATIAL_AVG_GRIDS or value_pooling in _SPATIAL_AVG_GRIDS))
        or (pooling == "attention") != (value_pooling == "attention")
    ):
        raise ValueError(f"Unsupported Cross-Area K/V pooling: {pooling!r}, {value_pooling!r}")
    p4_modules = tuple(p4_modules)
    if pooling == "attention" and any(not hasattr(module, "_cross_area_attention_pool") for module in p4_modules):
        raise ValueError("Install Attention Pooling before selecting it")
    for module in p4_modules:
        module._cross_area_pooling = (pooling, value_pooling)
