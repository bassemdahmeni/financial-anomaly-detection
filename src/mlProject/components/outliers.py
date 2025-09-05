from dataclasses import dataclass
from typing import Tuple
import pandas as pd
import numpy as np
from mlProject.entity.config_entity import OutlierConfig
from mlProject import logger


class OutlierHandler:
    def __init__(self, cfg: OutlierConfig):
        self.cfg = cfg

    def _high_outliers(self, s: pd.Series, lo_q: float, hi_q: float) -> pd.Series:
        q1 = s.quantile(lo_q)
        q3 = s.quantile(hi_q)
        iqr = q3 - q1
        return s > (q3 + 1.5 * iqr)

    def _low_outliers(self, s: pd.Series, lo_q: float) -> pd.Series:
        return s < s.quantile(lo_q)

    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        # Compute masks
        rec = df['Recency']
        vol = df['TotalVolume']
        freq = df['Frequency']

        rec_lo = self.cfg.recency.get('lo_quantile', 0.05)
        vol_lo = self.cfg.volume.get('lo_quantile', 0.05)
        vol_hi = self.cfg.volume.get('hi_quantile', 0.95)
        frq_lo = self.cfg.frequency.get('lo_quantile', 0.10)
        frq_hi = self.cfg.frequency.get('hi_quantile', 0.90)

        recency_mask = self._low_outliers(rec, rec_lo)
        volume_mask  = self._high_outliers(vol, vol_lo, vol_hi)
        freq_mask    = self._high_outliers(freq, frq_lo, frq_hi)

        idx_rec = set(df.index[recency_mask])
        idx_vol = set(df.index[volume_mask])
        idx_freq = set(df.index[freq_mask])

        all_idx = idx_rec | idx_vol | idx_freq

        # Build category assignments
        out_df = df.loc[list(all_idx)].copy()
        out_df['Cluster'] = np.nan

        # all three
        all_three = idx_rec & idx_vol & idx_freq
        out_df.loc[list(all_three), 'Cluster'] = -4
        # pairs
        vol_freq = (idx_vol & idx_freq) - all_three
        vol_rec  = (idx_vol & idx_rec) - all_three
        freq_rec = (idx_freq & idx_rec) - all_three

        out_df.loc[list(vol_freq), 'Cluster'] = -1  # prioritize volume
        out_df.loc[list(vol_rec),  'Cluster'] = -1
        out_df.loc[list(freq_rec), 'Cluster'] = -2

        # singles
        vol_only  = idx_vol - idx_freq - idx_rec
        freq_only = idx_freq - idx_vol - idx_rec
        rec_only  = idx_rec - idx_vol - idx_freq

        out_df.loc[list(vol_only),  'Cluster'] = -1
        out_df.loc[list(freq_only), 'Cluster'] = -2
        out_df.loc[list(rec_only),  'Cluster'] = -3

        # Non-outliers
        non_out = df.loc[~df.index.isin(all_idx)].copy()

        logger.info(
            f"Outliers: vol={len(vol_only)}, freq={len(freq_only)}, rec={len(rec_only)}, pairs={len(vol_freq)+len(vol_rec)+len(freq_rec)}, all3={len(all_three)}; non_out={len(non_out)}"
        )
        return non_out, out_df
