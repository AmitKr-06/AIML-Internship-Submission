from pandas import DataFrame
from sklearn.model_selection import train_test_split

from src.artifact import DataIngestionArtifact
from src.config import DataIngestionConfig, get_data_ingestion_config
from src.exception import ChurnShieldError, DataIngestionError, wrap_error
from src.logger import get_logger
from src.utils import print_stage_summary, read_csv, save_csv

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self, config: DataIngestionConfig = None):
        """
        :param config: configuration for data ingestion (defaults to the one in src/config.py)
        """
        self.config = config or get_data_ingestion_config()
        self.steps_done = []

    def load_raw_data(self) -> DataFrame:
        """Reads the raw Telco CSV. Nothing is cleaned here."""
        df = read_csv(self.config.raw_data_path)
        if df.empty:
            raise DataIngestionError(f"Raw file is empty: {self.config.raw_data_path}")
        self.steps_done.append(f"Loaded raw file '{self.config.raw_data_path.name}' with shape {df.shape}")
        return df

    def split_data(self, df: DataFrame):
        """Stratified 70 / 15 / 15 split on Churn (same steps as notebook 01)."""
        train_df, temp_df = train_test_split(
            df, test_size=self.config.test_size,
            stratify=df[self.config.target_raw], random_state=self.config.seed)
        val_df, test_df = train_test_split(
            temp_df, test_size=self.config.val_fraction,
            stratify=temp_df[self.config.target_raw], random_state=self.config.seed)

        rates = [round(float((d[self.config.target_raw] == "Yes").mean()), 4)
                 for d in (train_df, val_df, test_df)]
        self.steps_done.append(f"Stratified split on '{self.config.target_raw}' "
                               f"(seed {self.config.seed}), churn rate train/val/test = {rates}")
        return train_df, val_df, test_df

    def save_splits(self, train_df: DataFrame, val_df: DataFrame, test_df: DataFrame) -> None:
        save_csv(train_df, self.config.train_path)
        save_csv(val_df, self.config.val_path)
        save_csv(test_df, self.config.test_path)
        self.steps_done.append(f"Saved the three splits (unchanged) to '{self.config.ingested_dir.name}/'")

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            logger.info("Data ingestion started")
            df = self.load_raw_data()
            train_df, val_df, test_df = self.split_data(df)
            self.save_splits(train_df, val_df, test_df)

            artifact = DataIngestionArtifact(
                train_file_path=self.config.train_path,
                val_file_path=self.config.val_path,
                test_file_path=self.config.test_path,
                rows={"raw": len(df), "train": len(train_df),
                      "validation": len(val_df), "test": len(test_df)},
            )
            logger.info("Data ingestion artifact: %s", artifact)
            return artifact
        except ChurnShieldError:
            raise
        except Exception as e:
            raise wrap_error(e, DataIngestionError, "Data ingestion failed") from e


if __name__ == "__main__":
    ingestion = DataIngestion()
    artifact = ingestion.initiate_data_ingestion()
    print_stage_summary(
        "DATA INGESTION",
        steps=ingestion.steps_done,
        shapes={f"{name} rows": rows for name, rows in artifact.rows.items()},
    )