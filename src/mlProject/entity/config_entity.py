from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    local_data_file: Path
    unzip_dir: Path



@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: Path
    raw_txt_dir: Path
    parsed_csv_dir: Path
    status_file: Path
    schemas: dict  # maps file stem → list of expected column names


# New entities for downstream stages
@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: Path
    data_path: Path
    clean_file: str
    feature_file: str
    visualization_dir: Path
    json_column: str
    date_column: str
    id_column: str
    pnl_column: str
    notional_column: str
    trader_column: str
    drop_columns: List[str]

@dataclass(frozen=True)
class FeatureEngineeringConfig:
    features_dir: Path
    groupby_id: str
    total_volume_col: str
    pnl_col: str
    trader_col: str
    features_csv: str

@dataclass(frozen=True)
class OutlierConfig:
    recency: Dict
    volume: Dict
    frequency: Dict

@dataclass(frozen=True)
class ClusteringConfig:
    outputs_dir: Path
    scaler: str
    kmeans: Dict
    chosen_k: int
    label_map: Dict

@dataclass(frozen=True)
class TimeSeriesConfig:
    sequences_dir: Path
    models_dir: Path
    plots_dir: Path
    clusters: List[str]
    window_size: int
    min_dates: int
    lstm: Dict
    weights: Dict
    seq_cluster: Dict
