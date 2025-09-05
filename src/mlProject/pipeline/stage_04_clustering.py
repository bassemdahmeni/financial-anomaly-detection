from mlProject.config.configuration import ConfigurationManager
from mlProject.components.outliers import OutlierHandler
from mlProject.components.clustering import KMeansClustering
from mlProject import logger
import pandas as pd
from pathlib import Path

STAGE_NAME = "Clustering"

class ClusteringTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        cfg_mgr = ConfigurationManager()
        cl_cfg = cfg_mgr.get_clustering_config()

        # Load features from previous stage
        feats_csv = Path(cfg_mgr.get_data_transformation_config().root_dir) / cfg_mgr.get_data_transformation_config().feature_file
        feats = pd.read_csv(feats_csv)

        # Outliers
        ocfg = cfg_mgr.get_outlier_config()
        non_out, out_df = OutlierHandler(ocfg).run(feats)

        # Clustering
        full_df, model = KMeansClustering(cl_cfg).run(non_out, out_df)
        return full_df

if __name__ == '__main__':
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        obj = ClusteringTrainingPipeline()
        obj.main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
