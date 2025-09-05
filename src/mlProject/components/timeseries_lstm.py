from __future__ import annotations
from pathlib import Path
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
from mlProject import logger
from mlProject.entity.config_entity import TimeSeriesConfig


class LSTMAutoencoder(nn.Module):
    def __init__(self, seq_len=30, n_features=1, hidden_dim=96, latent_dim=48):
        super().__init__()
        self.seq_len = seq_len
        self.enc_lstm1 = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.enc_lstm2 = nn.LSTM(hidden_dim, latent_dim, batch_first=True)
        self.dec_lstm1 = nn.LSTM(latent_dim, hidden_dim // 2, batch_first=True)
        self.dec_lstm2 = nn.LSTM(hidden_dim // 2, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        x, _ = self.enc_lstm1(x)
        x, _ = self.enc_lstm2(x)
        z = x[:, -1, :]
        z = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        x, _ = self.dec_lstm1(z)
        x, _ = self.dec_lstm2(x)
        return self.output(x)


def _make_loader(arr: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    tensor = torch.from_numpy(arr).float()
    return DataLoader(TensorDataset(tensor, tensor), batch_size=batch_size, shuffle=shuffle)


class LSTMAutoencoderTrainer:
    def __init__(self, cfg: TimeSeriesConfig):
        self.cfg = cfg
        Path(self.cfg.models_dir).mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _train_single(self, X: np.ndarray, cluster_name: str, target_name: str) -> Path:
        p = self.cfg.lstm
        model = LSTMAutoencoder(
            seq_len=p['seq_len'], n_features=p['n_features'], hidden_dim=p['hidden_dim'], latent_dim=p['latent_dim']
        ).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=p['lr'])
        crit = nn.MSELoss()

        train_loader = _make_loader(X, p['batch_size'], True)
        best_loss = float('inf')
        best_path = Path(self.cfg.models_dir) / f"best_{target_name}_{cluster_name}.pth"

        for epoch in range(p['epochs']):
            model.train()
            total = 0.0
            for xb, _ in train_loader:
                xb = xb.to(self.device)
                recon = model(xb)
                loss = crit(recon, xb)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), p['grad_clip'])
                opt.step()
                total += loss.item() * xb.size(0)
            epoch_loss = total / len(train_loader.dataset)
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                torch.save(model.state_dict(), best_path)
            if (epoch + 1) % 20 == 0:
                logger.info(f"{target_name} cluster {cluster_name} epoch {epoch+1}/{p['epochs']} loss={epoch_loss:.4f}")
        return best_path

    def train_all(self, prepared: Dict[str, Dict[str, Path]]):
        for clabel, paths in prepared.items():
            # Margin model
            X_margin = np.load(paths['margin'])
            best_mg = self._train_single(X_margin, clabel, 'margin')
            # PL model
            X_pl = np.load(paths['pl'])
            best_pl = self._train_single(X_pl, clabel, 'pl')
            logger.info(f"Saved models: {best_mg.name}, {best_pl.name} for cluster {clabel}")

    def compute_errors(self, prepared: Dict[str, Dict[str, Path]]) -> Dict[str, Path]:
        errors_paths: Dict[str, Path] = {}
        p = self.cfg.lstm
        for clabel, paths in prepared.items():
            meta = pd.read_csv(paths['meta'])

            # Margin errors
            X_margin = np.load(paths['margin'])
            model_mg = LSTMAutoencoder(p['seq_len'], p['n_features'], p['hidden_dim'], p['latent_dim']).to(self.device)
            model_mg.load_state_dict(torch.load(Path(self.cfg.models_dir) / f"best_margin_{clabel}.pth", map_location=self.device))
            model_mg.eval()
            with torch.no_grad():
                X_t = torch.from_numpy(X_margin).float().to(self.device)
                rec = model_mg(X_t)
                err_mg = ((X_t - rec) ** 2).mean(dim=(1, 2)).cpu().numpy()

            # PL errors
            X_pl = np.load(paths['pl'])
            model_pl = LSTMAutoencoder(p['seq_len'], p['n_features'], p['hidden_dim'], p['latent_dim']).to(self.device)
            model_pl.load_state_dict(torch.load(Path(self.cfg.models_dir) / f"best_pl_{clabel}.pth", map_location=self.device))
            model_pl.eval()
            with torch.no_grad():
                X_t = torch.from_numpy(X_pl).float().to(self.device)
                rec = model_pl(X_t)
                err_pl = ((X_t - rec) ** 2).mean(dim=(1, 2)).cpu().numpy()

            out_df = meta.copy()
            out_df['ReconstructionError_margin'] = err_mg
            out_df['ReconstructionError_pl'] = err_pl

            out_csv = Path(self.cfg.sequences_dir) / f"errors_{clabel}.csv"
            out_df.to_csv(out_csv, index=False)
            errors_paths[clabel] = out_csv
            logger.info(f"Saved errors CSV for cluster {clabel}: {out_csv}")
        return errors_paths
