from dataclasses import dataclass

from dir_configs import add_rootpath, ROOT_DIR
import os

@dataclass
class BaseRagConfig:
    dataset_name:str
    persist_dir: str | None  = None
    csv_file: str | None = None

    def __post_init__(self):
        self.persist_dir = add_rootpath( f"storage/{self.dataset_name}")
