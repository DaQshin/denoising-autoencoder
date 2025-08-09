from torchvision import datasets, transforms
from torchvision.transforms import ToTensor
from torch.utils.data import DataLoader
from noise import NoisyDataset


def load_data(batch_size:int=256, num_workers:int=2):
    train_data = datasets.FashionMNIST(
    root='data',
    train=True,
    download=True,
    transform=ToTensor(),
    target_transform=None
)

    test_data = datasets.FashionMNIST(
        root='data',
        train=False,
        download=True,
        transform=ToTensor()
    )

    train_data = NoisyDataset(train_data)
    test_data = NoisyDataset(test_data)

    train_dataloader = DataLoader(train_data, 
                                batch_size=batch_size, 
                                shuffle=True, 
                                num_workers=num_workers, 
                                pin_memory=True, 
                                persistent_workers=True)

    test_dataloader = DataLoader(test_data, 
                                batch_size=batch_size, 
                                num_workers=num_workers, 
                                pin_memory=True, 
                                persistent_workers=True)
    
    return train_dataloader, test_dataloader


