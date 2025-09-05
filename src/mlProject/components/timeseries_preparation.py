from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from mlProject import logger
from mlProject.entity.config_entity import TimeSeriesConfig


class TimeSeriesPreparator:
    def __init__(self, cfg: TimeSeriesConfig):
        self.cfg = cfg
        Path(self.cfg.sequences_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cfg.plots_dir).mkdir(parents=True, exist_ok=True)

    def _daily_aggregate(self, df: pd.DataFrame) -> pd.DataFrame:
        return (
            df.groupby(['Counterparty2Id', 'TradeDate'], as_index=False)[['pl', 'margin']].sum()
        )

    def _normalize_sequence(self, seq: np.ndarray, eps: float = 1e-3) -> Tuple[np.ndarray, float, float]:
        m = float(np.mean(seq))
        s = float(np.std(seq))
        if s < eps:
            s = eps
        return (seq - m) / s, m, s

    def _build_sequences(self, df_daily: pd.DataFrame, window_size: int) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        sequences_pl: List[np.ndarray] = []
        sequences_margin: List[np.ndarray] = []
        client_ids: List[int] = []
        first_dates: List[pd.Timestamp] = []
        last_dates: List[pd.Timestamp] = []
        avg_freqs: List[float] = []

        for client_id, grp in df_daily.groupby('Counterparty2Id'):
            g = grp.sort_values('TradeDate').reset_index(drop=True)
            N = len(g)
            i = 0
            while i + window_size <= N:
                w = g.iloc[i:i+window_size]
                seq_pl = w['pl'].values.astype(float)
                seq_mg = w['margin'].values.astype(float)

                seq_pl_norm, _, _ = self._normalize_sequence(seq_pl)
                seq_mg_norm, _, _ = self._normalize_sequence(seq_mg)

                sequences_pl.append(seq_pl_norm)
                sequences_margin.append(seq_mg_norm)
                client_ids.append(client_id)
                first_dates.append(pd.to_datetime(w['TradeDate'].iloc[0]))
                last_dates.append(pd.to_datetime(w['TradeDate'].iloc[-1]))
                span = (last_dates[-1] - first_dates[-1]).days
                avg_freqs.append(span / (window_size - 1) if window_size > 1 and span > 0 else 0.0)
                i += window_size  # non-overlapping

        X_pl = np.array(sequences_pl, dtype=np.float32).reshape(-1, window_size, 1)
        X_mg = np.array(sequences_margin, dtype=np.float32).reshape(-1, window_size, 1)
        meta = pd.DataFrame({
            'ClientID': client_ids,
            'FirstTransactionDate': first_dates,
            'LastTransactionDate': last_dates,
            'TransactionCount': window_size,
            'DaySpan': [(ld - fd).days for fd, ld in zip(first_dates, last_dates)],
            'AvgFrequency': avg_freqs,
        })
        return X_pl, X_mg, meta

    def run(self) -> Dict[str, Dict[str, Path]]:
        # Load cleaned transactional data
        from mlProject.config.configuration import ConfigurationManager
        cfg_mgr = ConfigurationManager()
        tcfg = cfg_mgr.get_data_transformation_config()
        cleaned_path = Path(tcfg.root_dir) / tcfg.clean_file
        df = pd.read_csv(cleaned_path)
        df['TradeDate'] = pd.to_datetime(df['TradeDate'], errors='coerce')

        # Load clustering results and map labels to transactional data
        from mlProject.entity.config_entity import ClusteringConfig
        ccfg = cfg_mgr.get_clustering_config()
        clustering_csv = ccfg.outputs_dir / 'full_clustering.csv'
        labels_df = pd.read_csv(clustering_csv)
        label_map = labels_df.set_index('Counterparty2Id')['ClusterLabel']
        df['ClusterLabel'] = df['Counterparty2Id'].map(label_map)
        df = df.dropna(subset=['ClusterLabel']).copy()

        results: Dict[str, Dict[str, Path]] = {}
        min_dates = self.cfg.min_dates
        window_size = self.cfg.window_size

        for clabel in self.cfg.clusters:
            dfc = df[df['ClusterLabel'] == clabel].copy()
            # keep clients with >= min_dates unique dates
            valid_clients = (
                dfc.groupby('Counterparty2Id')['TradeDate'].nunique().loc[lambda x: x >= min_dates].index
            )
            dff = dfc[dfc['Counterparty2Id'].isin(valid_clients)].copy()
            daily = self._daily_aggregate(dff)
            if daily.empty:
                logger.info(f"No data for cluster {clabel} after filtering. Skipping.")
                continue

            X_pl, X_mg, meta = self._build_sequences(daily, window_size)

            # Save arrays and metadata
            out_base = Path(self.cfg.sequences_dir)
            pl_path = out_base / f"X_pl_{clabel}.npy"
            mg_path = out_base / f"X_margin_{clabel}.npy"
            md_path = out_base / f"sequence_meta_{clabel}.csv"
            np.save(pl_path, X_pl)
            np.save(mg_path, X_mg)
            meta.to_csv(md_path, index=False)
            results[clabel] = {"pl": pl_path, "margin": mg_path, "meta": md_path}
            logger.info(f"Prepared sequences for cluster {clabel}: X_pl={X_pl.shape}, X_margin={X_mg.shape}")

        return results
