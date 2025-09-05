from mlProject.config.configuration import ConfigurationManager
from mlProject.components.data_transformation import DataTransformation
from mlProject.components.feature_engineering import FeatureEngineering
from mlProject import logger

STAGE_NAME = "Data Transformation & Feature Engineering"

class DataTransformationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        cfg_mgr = ConfigurationManager()
        tcfg = cfg_mgr.get_data_transformation_config()
        fcfg = cfg_mgr.get_feature_config()

        transformer = DataTransformation(tcfg)
        cleaned_df = transformer.run()

        fe = FeatureEngineering(fcfg)
        features_df = fe.run(cleaned_df)
        return features_df

if __name__ == '__main__':
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        obj = DataTransformationTrainingPipeline()
        obj.main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
