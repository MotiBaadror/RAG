import os
from dataclasses import dataclass


@dataclass
class BaseExpConfig:
    exp_name: str
    out_dir: str
    qna_file: str

    def __post_init__(self):
        version = 0
        while os.path.exists(os.path.join(self.out_dir, f'{self.exp_name}',f'version_{version}')):
            version +=1

        self.out_dir = os.path.join(self.out_dir, f'{self.exp_name}',f'version_{version}')
        os.makedirs(self.out_dir, exist_ok=True)
