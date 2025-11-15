import model 
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

class Trainer:
    def __init__(self, vit: model.VisionTransformer, num_epochs: int, lr: int,
                 train_loader: DataLoader, val_loader: DataLoader, device: str):
        self.vit = vit
        self.num_epochs = num_epochs
        self.train_loader = train_loader
        self.val_loader = val_loader 
        self.device = device

        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.vit.parameters(), lr = lr)


    def train(self):
        self.vit.train()
        for epoch in range(self.num_epochs):
            epoch_loss = 0
            for X, y in self.train_loader:
                self.optimizer.zero_grad()

                X, y = X.to(self.device), y.to(self.device)

                encoder_output = self.vit.encode(X) # (batch_size, D)
                logits = self.vit.project(encoder_output) # (batch_size, num_classes)

                loss = self.loss_fn(logits, y)
                epoch_loss += loss.item()
                loss.backward()

                self.optimizer.step()
            
            print(f'Epoch {epoch + 1}: \tLoss: {epoch_loss}')
    

    def eval(self):
        self.vit.eval()
        total_loss = 0
        with torch.no_grad():
            for X, y in self.val_loader:

                X, y = X.to(self.device), y.to(self.device)

                encoder_output = self.vit.encode(X) # (batch_size, D)
                logits = self.vit.project(encoder_output) # (batch_size, num_classes)

                loss = self.loss_fn(logits, y)
                total_loss += loss.item()
            
            print(f'Average Batch Loss: {total_loss / len(self.val_loader)}')

    def save_model(self):
        torch.save(self.vit.state_dict(), 'model.pt')
        print('Saved model state to model.pt')