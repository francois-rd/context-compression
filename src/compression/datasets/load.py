from dataclasses import dataclass, field

from .base import DatasetManager, DatasetName
from .accord import AccordConfig, AccordDatasetManager
from .fakepedia import FakePediaConfig, FakePediaDatasetManager
from .piqa import PiqaConfig, PiqaDatasetManager


@dataclass
class DatasetConfigs:
    accord: AccordConfig = field(default_factory=AccordConfig)
    fake_pedia: FakePediaConfig = field(default_factory=FakePediaConfig)
    piqa: PiqaConfig = field(default_factory=PiqaConfig)


def load_dataset_manager(
    name: DatasetName, cfg: DatasetConfigs, *args, **kwargs
) -> DatasetManager:
    cfg = getattr(cfg, name.value.lower(), None)
    if name == DatasetName.MISSING:
        raise ValueError(f"Missing runtime dataset: {name}")
    elif name == DatasetName.ACCORD:
        return AccordDatasetManager(cfg=cfg, *args, **kwargs)
    elif name == DatasetName.FAKE_PEDIA:
        return FakePediaDatasetManager(cfg=cfg, *args, **kwargs)
    elif name == DatasetName.PIQA:
        return PiqaDatasetManager(cfg=cfg, *args, **kwargs)
    else:
        raise ValueError(f"Unsupported dataset type: {name}")
