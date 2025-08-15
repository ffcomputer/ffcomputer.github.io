import torch


def fourier_positional_encoding(
        tensor, num_encode, max_freq, include_input
):
    encoding = [tensor] if include_input else []
    frequency_bands = max_freq ** torch.linspace(0., 1., steps=num_encode, dtype=torch.float32, device=tensor.device)
    for freq in frequency_bands:
        for func in [torch.sin, torch.cos]:
            encoding.append(func(tensor * freq))

    # Special case, for no positional encoding
    if len(encoding) == 1:
        return encoding[0]
    else:
        return torch.cat(encoding, dim=-1)
