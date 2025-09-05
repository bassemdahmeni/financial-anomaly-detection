from __future__ import annotations
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from mlProject import logger
from mlProject.entity.config_entity import TimeSeriesConfig


def _count_local_variations(seq: np.ndarray, method: str = 'iqr', factor: float = 1.5) -> int:
    deltas = np.abs(np.diff(seq))
    if deltas.size == 0:
        return 0
    if method == 'std':
        thr = deltas.mean() + factor * deltas.std()
    else:
        q1, q3 = np.percentile(deltas, [25, 75])
        thr = q3 + factor * (q3 - q1)
    return int((deltas > thr).sum())


class TimeSeriesPostProcess:
    def __init__(self, cfg: TimeSeriesConfig):
        self.cfg = cfg

    def run(self, prepared: Dict[str, Dict[str, Path]], errors_paths: Dict[str, Path]) -> Dict[str, Path]:
        outputs: Dict[str, Path] = {}
        for clabel, paths in prepared.items():
            meta = pd.read_csv(paths['meta'])
            X_pl = np.load(paths['pl'])
            X_mg = np.load(paths['margin'])
            errs = pd.read_csv(errors_paths[clabel])

            # Local variation counts
            lv_pl = [
                _count_local_variations(seq.squeeze(-1), method='iqr', factor=1.5) for seq in X_pl
            ]
            lv_mg = [
                _count_local_variations(seq.squeeze(-1), method='iqr', factor=1.5) for seq in X_mg
            ]

            df = errs.copy()
            df['LocalVarCount_pl'] = lv_pl
            df['LocalVarCount_margin'] = lv_mg

            # Global errors (z-score + weights)
            scaler = StandardScaler()
            df['ReconstructionError_pl_z'] = scaler.fit_transform(df[['ReconstructionError_pl']])
            df['LocalVarCount_pl_z'] = scaler.fit_transform(df[['LocalVarCount_pl']])
            df['ReconstructionError_margin_z'] = scaler.fit_transform(df[['ReconstructionError_margin']])
            df['LocalVarCount_margin_z'] = scaler.fit_transform(df[['LocalVarCount_margin']])
            w_pl = self.cfg.weights['weight_pl']
            w_mg = self.cfg.weights['weight_margin']
            df['GlobalError_pl'] = w_pl * df['ReconstructionError_pl_z'] + (1 - w_pl) * df['LocalVarCount_pl_z']
            df['GlobalError_margin'] = w_mg * df['ReconstructionError_margin_z'] + (1 - w_mg) * df['LocalVarCount_margin_z']

            # Sequence-level clustering (KMeans)
            features = df[['GlobalError_pl', 'GlobalError_margin', 'DaySpan', 'AvgFrequency']].copy()
            features[['DaySpan', 'AvgFrequency']] = StandardScaler().fit_transform(features[['DaySpan', 'AvgFrequency']])
            n_clusters = self.cfg.seq_cluster['n_clusters']
            km = KMeans(n_clusters=n_clusters, random_state=0)
            df['seq_cluster'] = km.fit_predict(features)

            out_csv = Path(self.cfg.sequences_dir) / f"sequence_summary_{clabel}.csv"
            df.to_csv(out_csv, index=False)
            outputs[clabel] = out_csv
            logger.info(f"Saved sequence summary for cluster {clabel}: {out_csv}")
        return outputs
