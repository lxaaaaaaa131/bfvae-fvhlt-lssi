import torch


def permute_dims(z):
    assert z.dim() == 2, "Input tensor z must be 2-dimensional [batch_size, z_dim]"

    batch_size, _ = z.size()
    perm_z = []
    for z_j in z.split(1, 1):
        perm = torch.randperm(batch_size, device=z.device)
        perm_z.append(z_j[perm])

    return torch.cat(perm_z, dim=1)
