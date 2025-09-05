import pandas as pd
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from mlProject import logger
from mlProject.entity.config_entity import FeatureEngineeringConfig


class FeatureEngineering:
    def __init__(self, cfg: FeatureEngineeringConfig):
        self.cfg = cfg
        Path(self.cfg.features_dir).mkdir(parents=True, exist_ok=True)

    def _rfm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        gid = self.cfg.groupby_id
        date_col = 'TradeDate'
        total_volume_col = self.cfg.total_volume_col
        pnl_col = self.cfg.pnl_col
        trader_col = self.cfg.trader_col

        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        max_trade_date = df[date_col].max()

        agg = df.groupby(gid).agg(
            TotalVolume=(total_volume_col, 'sum'),
            WinRate=(pnl_col, lambda x: (x > 0).mean()),
            LastTrade=(date_col, 'max'),
            Frequency=(date_col, 'size'),
            TraderCo=(trader_col, 'nunique') if trader_col in df.columns else (date_col, 'size')
        )
        # Calculate ProfitFactor
        wins = df[df[pnl_col] > 0].groupby(gid)[pnl_col].sum()
        losses = df[df[pnl_col] < 0].groupby(gid)[pnl_col].sum().abs()
        pf = (wins / losses).replace([np.inf, -np.inf], 0.0).fillna(0.0)

        agg['Recency'] = (max_trade_date - agg['LastTrade']).dt.days
        agg['ProfitFactor'] = pf.reindex(agg.index).fillna(0.0)
        agg = agg.drop(columns=['LastTrade']).reset_index()
        return agg

    def run(self, cleaned_df: pd.DataFrame) -> pd.DataFrame:
        feats = self._rfm_features(cleaned_df)
        out_csv = Path(self.cfg.features_dir) / self.cfg.features_csv
        feats.to_csv(out_csv, index=False)
        logger.info(f"Saved features to: {out_csv}")
        return feats
