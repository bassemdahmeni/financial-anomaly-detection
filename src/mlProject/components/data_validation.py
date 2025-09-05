import zipfile
from mlProject import logger
from mlProject.utils.common import get_size
import pandas as pd
from mlProject.entity.config_entity import (DataValidationConfig)  

class DataValidation:
    def __init__(self, cfg: DataValidationConfig):
        self.cfg = cfg

    def convert_and_clean(self):
            raw, out = self.cfg.raw_txt_dir, self.cfg.parsed_csv_dir
            out.mkdir(parents=True, exist_ok=True)

            ug   = pd.read_csv(raw/"UserGroup.txt",           delimiter="\t")
            cp   = pd.read_csv(raw/"CounterpartyGroup.txt",   delimiter="\t")
            spot = pd.read_csv(raw/"FX SPOT DATA.txt",        delimiter="\t")

            spot.dropna(axis=1, how="all", inplace=True)

            ug.to_csv(out/"UserGroup.csv",          index=False)
            cp.to_csv(out/"CounterpartyGroup.csv",  index=False)
            spot.to_csv(out/"FX_SPOT_DATA.csv",     index=False)

            logger.info("TXT to CSV conversion & cleaning done.")
            return {"UserGroup": ug, "CounterpartyGroup": cp, "FX_SPOT_DATA": spot}

    def validate_schemas(self, dfs: dict) -> bool:
        overall = True
        # explicitly UTF-8 so emojis (if any) won’t crash, though we remove them below
        with open(self.cfg.status_file, "w", encoding="utf-8") as sf:
            for name, df in dfs.items():
                exp = set(self.cfg.schemas[name])
                got = set(df.columns)
                missing = exp - got
                extra   = got - exp

                if missing or extra:
                    overall = False
                    sf.write(f"{name} FAIL\n")
                    if missing:
                        sf.write(f"  missing: {sorted(missing)}\n")
                    if extra:
                        sf.write(f"  unexpected: {sorted(extra)}\n")
                    logger.error(f"{name} schema FAIL (missing={missing}, extra={extra})")
                else:
                    sf.write(f"{name} PASS\n")
                    logger.info(f"{name} schema PASS.")

            sf.write(f"\nOverall validation: {overall}\n")

        return overall
