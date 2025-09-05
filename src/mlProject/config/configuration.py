from mlProject.constants import *
from mlProject.utils.common import read_yaml, create_directories
from mlProject.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    FeatureEngineeringConfig,
    OutlierConfig,
    ClusteringConfig,
    TimeSeriesConfig,
)
from pathlib import Path

class ConfigurationManager:
    def __init__(
        self,
        config_filepath=CONFIG_FILE_PATH,
        params_filepath=PARAMS_FILE_PATH,
        schema_filepath=SCHEMA_FILE_PATH
    ):
        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        self.schema = read_yaml(schema_filepath)

        create_directories([self.config.artifacts_root])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion

        create_directories([config.root_dir])

        data_ingestion_config = DataIngestionConfig(
            root_dir=config.root_dir,
            local_data_file=config.local_data_file,  
            unzip_dir=config.unzip_dir
        )

        return data_ingestion_config


    def get_data_validation_config(self) -> DataValidationConfig:
        dv = self.config.data_validation
        create_directories([dv.root_dir, dv.parsed_csv_dir])

        return DataValidationConfig(
            root_dir=Path(dv.root_dir),
            raw_txt_dir=Path(dv.raw_txt_dir),
            parsed_csv_dir=Path(dv.parsed_csv_dir),
            status_file=Path(dv.status_file),
            schemas=self.schema["COLUMNS"]
        )

    # New getters
    def get_data_transformation_config(self) -> DataTransformationConfig:
        t = self.config.data_transformation
        create_directories([t.root_dir, t.visualization_dir])
        return DataTransformationConfig(
            root_dir=Path(t.root_dir),
            data_path=Path(t.data_path),
            clean_file=t.clean_file,
            feature_file=t.feature_file,
            visualization_dir=Path(t.visualization_dir),
            json_column=t.json_column,
            date_column=t.date_column,
            id_column=t.id_column,
            pnl_column=t.pnl_column,
            notional_column=t.notional_column,
            trader_column=t.trader_column,
            drop_columns=list(t.drop_columns),
        )

    def get_feature_config(self) -> FeatureEngineeringConfig:
        t = self.config.data_transformation
        create_directories([t.root_dir])
        return FeatureEngineeringConfig(
            features_dir=Path(t.root_dir),
            groupby_id=self.config.data_transformation.id_column,
            total_volume_col=self.config.data_transformation.notional_column,
            pnl_col=self.config.data_transformation.pnl_column,
            trader_col=self.config.data_transformation.trader_column,
            features_csv=self.config.data_transformation.feature_file,
        )

    def get_outlier_config(self) -> OutlierConfig:
        o = self.config.outliers if hasattr(self.config, 'outliers') else None
        if o is None:
            # default thresholds if not set
            return OutlierConfig(
                recency={"lo_quantile": 0.05, "hi_quantile": 0.95, "method": "upper_only"},
                volume={"lo_quantile": 0.05, "hi_quantile": 0.95, "method": "upper_only"},
                frequency={"lo_quantile": 0.10, "hi_quantile": 0.90, "method": "upper_only"},
            )
        return OutlierConfig(recency=o.recency, volume=o.volume, frequency=o.frequency)

    def get_clustering_config(self) -> ClusteringConfig:
        cl = self.config.clustering
        create_directories([Path(cl.outputs.plots_dir)])
        return ClusteringConfig(
            outputs_dir=Path(cl.outputs.plots_dir).parent,
            scaler=cl.scaler,
            kmeans=cl.kmeans,
            chosen_k=cl.chosen_k,
            label_map=cl.label_map,
        )

    def get_timeseries_config(self) -> TimeSeriesConfig:
        ts = self.config.timeseries
        create_directories([
            Path(ts.outputs.sequences_dir),
            Path(ts.outputs.models_dir),
            Path(ts.outputs.plots_dir)
        ])
        return TimeSeriesConfig(
            sequences_dir=Path(ts.outputs.sequences_dir),
            models_dir=Path(ts.outputs.models_dir),
            plots_dir=Path(ts.outputs.plots_dir),
            clusters=list(ts.clusters),
            window_size=ts.window_size,
            min_dates=ts.min_dates,
            lstm=ts.lstm,
            weights=self.config.timeseries.global_error,
            seq_cluster=self.config.timeseries.seq_cluster,
        )

