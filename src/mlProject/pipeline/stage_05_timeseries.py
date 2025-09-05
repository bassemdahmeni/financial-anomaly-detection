from mlProject.config.configuration import ConfigurationManager
from mlProject.components.timeseries_preparation import TimeSeriesPreparator
from mlProject.components.timeseries_lstm import LSTMAutoencoderTrainer
from mlProject.components.timeseries_postprocess import TimeSeriesPostProcess
from mlProject import logger

STAGE_NAME = "Time Series (prep + LSTM + postprocess)"

class TimeSeriesTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        cfg_mgr = ConfigurationManager()
        tscfg = cfg_mgr.get_timeseries_config()

        # Prepare sequences per cluster
        preparator = TimeSeriesPreparator(tscfg)
        prepared = preparator.run()
        if not prepared:
            logger.info("No time series data prepared; skipping TS stages.")
            return None

        # Train LSTM autoencoders per cluster (margin + pl)
        trainer = LSTMAutoencoderTrainer(tscfg)
        trainer.train_all(prepared)

        # Compute reconstruction errors
        errors = trainer.compute_errors(prepared)

        # Post-process: local var counts, global errors, clustering
        postp = TimeSeriesPostProcess(tscfg)
        summaries = postp.run(prepared, errors)
        return summaries

if __name__ == '__main__':
    try:
        logger.info(f">>>>>> stage {STAGE_NAME} started <<<<<<")
        obj = TimeSeriesTrainingPipeline()
        obj.main()
        logger.info(f">>>>>> stage {STAGE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
