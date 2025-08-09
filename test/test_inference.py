from src.model import AutoEncoder
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def test_inference():
    model = AutoEncoder().to(device)
    model.eval()
    dummy_input = torch.randn(3, 1, 28, 28).to(device)

    with torch.no_grad():
        out = model(dummy_input)
    
    assert out.shape == dummy_input.shape, 'Inference output shape mismatch'
    assert torch.isfinite(out).all(), 'output contains non-finite values'