import dataclasses
from tqdm import tqdm

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Dataset
import numpy as np

@dataclasses.dataclass
class TrainingHistory:

    losses: list = dataclasses.field(default_factory=list)
    train_mae: list = dataclasses.field(default_factory=list)
    val_mae: list = dataclasses.field(default_factory=list)

    trained_model: torch.nn.Module | None = None


class Trainer:

    def __init__(self, model: torch.nn.Module, train_dataset: Dataset, val_dataset: Dataset) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

    def _load_data_loaders(self, batch_size=8):
        self.train_loader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=batch_size, shuffle=False)

    def _load_training_objects(self):
        self.loss_fn = torch.nn.MSELoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters())
        self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer)

    def train_epoch(self, device):
        self.model.train()

        all_predictions = []
        all_labels = []

        total_loss = 0.0
        for _, batch in enumerate(tqdm(self.train_loader)):
            batch.to(device)
            self.optimizer.zero_grad()
            pred = self.model(batch)
            loss = self.loss_fn(torch.squeeze(pred), batch.y.float())
            loss.backward()
            self.optimizer.step()
            total_loss += loss.mean().item()

            all_predictions.append(pred.cpu().detach().numpy())
            all_labels.append(batch.y.cpu().detach().numpy())

        all_predictions = np.concatenate(all_predictions).ravel()
        all_labels = np.concatenate(all_labels).ravel()
        train_mae = self.compute_metrics(all_predictions, all_labels)
        return total_loss / (len(self.train_loader)), train_mae

    def val_epoch(self, device):
        self.model.eval()

        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for _, batch in enumerate(tqdm(self.train_loader)):
                batch.to(device)
                pred = self.model(batch)
                all_predictions.append(pred.cpu().detach().numpy())
                all_labels.append(batch.y.cpu().detach().numpy())

        all_predictions = np.concatenate(all_predictions).ravel()
        all_labels = np.concatenate(all_labels).ravel()
        val_mae = self.compute_metrics(all_predictions, all_labels)
        return val_mae


    def compute_metrics(self, predictions, labels):
        err = abs(predictions - labels)
        return err.mean()

    def train(self, epochs: int, device, eval_period: int = 5, batch_size: int = 8):
        self._load_data_loaders(batch_size=batch_size)
        self._load_training_objects()

        self.model.to(device)
        history = TrainingHistory()
        for epoch in range(epochs):
            loss, train_mae = self.train_epoch(device)
            print(f'Epoch {epoch + 1}, Loss: {loss}, Train MAE: {train_mae}', end='')
            history.losses.append(loss)
            history.train_mae.append(train_mae)

            if epoch == 0 or (epoch + 1) % eval_period == 0:
                val_mae = self.val_epoch(device)
                history.val_mae.append(val_mae)
                print(f'Val MAE: {val_mae}', end='')

            print('')

        history.trained_model = self.model
        return history
