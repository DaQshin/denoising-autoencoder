from src.model import AutoEncoder
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def test_forward_pass():
    model = AutoEncoder().to(device)
    dummy_input = torch.randn(1, 1, 28, 28).to(device)  # example for grayscale 28x28 image
    output = model(dummy_input)
    assert output.shape == dummy_input.shape, "Output shape mismatch"


def test_reconstruction_loss():
    model = AutoEncoder().to(device)
    dummy_input = torch.randn(1, 1, 28, 28).to(device)
    output = model(dummy_input)
    loss_fn = torch.nn.MSELoss()
    loss = loss_fn(output, dummy_input)
    assert torch.isfinite(loss), "Loss is not finite"

def test_training_step():
    model = AutoEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    model.train()
    dummy_input = torch.randn(2, 1, 28, 28).to(device)
    optimizer.zero_grad()
    output = model(dummy_input)
    loss = loss_fn(output, dummy_input)
    loss.backward()
    optimizer.step()

    for param in model.parameters():
        assert param.grad is not None, "Gradient missing for param"
