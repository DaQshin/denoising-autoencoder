import torch
from torch.utils.data import Dataset

class Noise:

    @staticmethod
    def add_gaussian_noise(x, std=0.1):
        noise = torch.randn_like(x) * std
        return torch.clamp(x + noise, 0., 1.)

    @staticmethod
    def add_salt_pepper_noise(x, amount=0.05):
        x_noisy = x.clone()
        batch_size, c, h, w = x.shape
        num_salt = int(amount * h * w)
        for img in x_noisy:
            coords = torch.randint(0, h*w, (num_salt,))
            img.view(-1)[coords] = 1.0
            coords = torch.randint(0, h*w, (num_salt,))
            img.view(-1)[coords] = 0.0
        return x_noisy

    @staticmethod
    def add_noise(x, noise_type='gaussian'):
        if noise_type == 'gaussian':
            return Noise.add_gaussian_noise(x, std=0.1)
        elif noise_type == 'salt_pepper':
            return Noise.add_salt_pepper_noise(x, amount=0.05)
        else:
            raise ValueError(f"Unknown noise type {noise_type}")


class NoisyDataset(Dataset):
    def __init__(self, base_dataset, noise_type='gaussian'):
        self.base_dataset = base_dataset
        self.noise_type = noise_type

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        clean_img, _ = self.base_dataset[idx]
        noisy_img = Noise().add_noise(clean_img.unsqueeze(0), self.noise_type).squeeze(0)
        return noisy_img, clean_img