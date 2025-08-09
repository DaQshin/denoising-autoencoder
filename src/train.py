import torch
from model import AutoEncoder
import torch.nn as nn
from data.dataset import load_data
from tqdm.auto import tqdm

train_dataloader, test_dataloader = load_data()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

if device.type == 'cuda':
  torch.backends.cudnn.benchmark = True


model = AutoEncoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()
epochs = 10

for epoch in tqdm(range(epochs)): 
    model.train()
    train_loss = 0.0
    for (X, y) in train_dataloader:
        X, y = X.to(device), y.to(device)

        if device.type == 'cuda':
            with torch.amp.autocast(device_type='cuda'):
                y_pred = model(X)
                loss = loss_fn(y_pred, X)
        else:
            with torch.amp.autocast(device_type='cpu'):
                y_pred = model(X)
                loss = loss_fn(y_pred, X)

        optimizer.zero_grad(set_to_none=True)

        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
           loss.backward()
           optimizer.step()
    
    model.eval() 
    with torch.inference_mode():
      test_loss = 0.0
      for X, y in test_dataloader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        y_pred = model(X)
        loss = loss_fn(y_pred, X)
        test_loss += loss.detach()
      
    print(f'Epoch : {epoch} | Train Loss : {train_loss} | Test Loss : {test_loss}')