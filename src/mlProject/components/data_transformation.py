import json
from pathlib import Path
import pandas as pd
from mlProject import logger
from mlProject.entity.config_entity import DataTransformationConfig


class DataTransformation:
    def __init__(self, cfg: DataTransformationConfig):
        self.cfg = cfg
        Path(self.cfg.root_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cfg.visualization_dir).mkdir(parents=True, exist_ok=True)

    def _expand_json(self, df: pd.DataFrame) -> pd.DataFrame:
        col = self.cfg.json_column
        if col not in df.columns:
            logger.info(f"JSON column '{col}' not found, skipping expansion.")
            return df
        try:
            parsed = df[col].dropna().apply(lambda x: json.loads(x) if isinstance(x, str) else x)
            expanded = pd.json_normalize(parsed)
            df = pd.concat([df.drop(columns=[col]), expanded.reindex(df.index)], axis=1)
            return df
        except Exception as e:
            logger.exception(f"Failed to expand JSON column '{col}': {e}")
            return df

    def run(self) -> pd.DataFrame:
        src = Path(self.cfg.data_path)
        logger.info(f"Loading raw spot data from: {src}")
        df = pd.read_csv(src)

        # Drop all-empty columns and specified columns (if present)
        df.dropna(axis=1, how="all", inplace=True)
        drop_cols = [c for c in self.cfg.drop_columns if c in df.columns]
        if drop_cols:
            df.drop(columns=drop_cols, inplace=True)

        # JSON expand
        df = self._expand_json(df)

        # Type coercions
        date_col = self.cfg.date_column
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        else:
            logger.warning(f"Date column '{date_col}' not found in data.")

        # P&L coercion: convert comma decimal to dot then to numeric
        pnl_col = self.cfg.pnl_column
        if pnl_col in df.columns:
            df[pnl_col] = df[pnl_col].astype(str).str.replace(',', '.', regex=False)
            df[pnl_col] = pd.to_numeric(df[pnl_col], errors='coerce')
        else:
            logger.warning(f"PnL column '{pnl_col}' not found in data.")

        # Margin fillna with median if exists
        if 'margin' in df.columns:
            df['margin'] = df['margin'].fillna(df['margin'].median())

        # Keep key columns if exist
        id_col = self.cfg.id_column
        notional_col = self.cfg.notional_column
        keep = [c for c in [id_col, date_col, notional_col, pnl_col, 'margin', self.cfg.trader_column] if c in df.columns]
        if keep:
            df = df[keep + [c for c in df.columns if c not in keep]]

        # Save cleaned
        out_csv = Path(self.cfg.root_dir) / self.cfg.clean_file
        df.to_csv(out_csv, index=False)
        logger.info(f"Saved cleaned data to: {out_csv}")
        return df
