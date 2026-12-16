import torch


def get_target_mask(target, key):
    keys = (key,) if isinstance(key, str) else tuple(key)
    mask = None
    for single_key in keys:
        if single_key not in target:
            raise KeyError(
                f"target is missing required supervision mask: {single_key}"
            )
        current = target[single_key]
        if current.ndim != 1 or len(current) != len(target["boxes"]):
            raise ValueError(
                f"target[{single_key!r}] must have shape "
                f"[{len(target['boxes'])}], got {tuple(current.shape)}"
            )
        current = current.bool()
        mask = current if mask is None else mask | current
    return mask


def filter_matched_indices(indices, targets, mask_key):
    filtered = []
    for (src_idx, tgt_idx), target in zip(indices, targets):
        mask = get_target_mask(target, mask_key)
        keep = mask[tgt_idx.to(mask.device)].to(src_idx.device)
        filtered.append((src_idx[keep], tgt_idx[keep.to(tgt_idx.device)]))
    return filtered


def count_supervised_targets(targets, mask_key, device):
    count = sum(get_target_mask(target, mask_key).sum().item() for target in targets)
    return torch.as_tensor([count], dtype=torch.float32, device=device)
