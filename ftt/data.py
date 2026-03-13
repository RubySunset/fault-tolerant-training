import torch


class RandomTokenLoader:
    def __init__(self, vocab_size: int, ctx_len: int, batch_size: int, seed: int, device: torch.device):
        self.vocab_size = vocab_size
        self.ctx_len = ctx_len
        self.batch_size = batch_size
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randint(
            0, self.vocab_size,
            (self.batch_size, self.ctx_len + 1),
            generator=self.gen, device=self.device, dtype=torch.long,
        )
        return x[:, :-1], x[:, 1:]
