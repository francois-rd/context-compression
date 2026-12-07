from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from ...core import PromptKey
from ...io import PathConfig, load_json

from ..base import (
    DatasetConfig,
    DatasetManager,
    DatasetName,
    DataSlice,
    DataSliceManager,
    Instance,
    SliceName,
)

from .dataclasses import FakePediaInstance, FakePediaLabel, FakePediaMetaData
from .surfacer import (
    FactParagraphSurfacer,
    FakePediaInstanceSurfacer,
    FakePediaQADataSurfacer,
)


@dataclass
class FakePediaConfig(DatasetConfig):
    seed_for_answer_ordering: int = 314159


class FakePediaFactuality(Enum):
    F = "F"
    NF = "NF"

    def is_factual(self) -> bool:
        return self == FakePediaFactuality.F


@dataclass
class FakePediaWrapperForInstance(Instance):
    meta_data: FakePediaMetaData = field(default=None)

    def is_correct(self, llm_answer: Any) -> bool:
        if not isinstance(llm_answer, FakePediaLabel):
            raise ValueError(
                f"Instance {self.instance_id}: llm output is not a Label: {llm_answer}"
            )
        label: FakePediaLabel | None = self.flow_through_data.get("correct_label", None)
        if label is None:
            raise ValueError(f"Instance {self.instance_id}: missing correct label.")
        return label.strip() == str(llm_answer).strip()


class FakePediaDataSlice(DataSlice):
    def __init__(
        self,
        name: SliceName,
        dataset_name: DatasetName,
        factuality: FakePediaFactuality,
        instances: list[FakePediaInstance],
    ):
        wrapped = []
        for instance in instances:
            if factuality == FakePediaFactuality.F:
                correct_label = instance.meta_data.fact_parent.object
            elif factuality == FakePediaFactuality.NF:
                correct_label = instance.meta_data.object
            else:
                raise ValueError(f"Unsupported: {factuality}")
            wrapper = FakePediaWrapperForInstance(
                instance_id=f"{instance.meta_data.rel_p_id}_{factuality.value}",
                core_text=instance.text,
                flow_through_data=dict(
                    answer_choices=instance.meta_data.get_answer_choices(),
                    correct_label=correct_label,
                ),
                meta_data=instance.meta_data,
            )
            wrapped.append(wrapper)
        super().__init__(name, dataset_name, wrapped)

    def get_prompt_key(self) -> PromptKey:
        return f"{self.dataset_name.value.lower()}"


class FakePediaLoader:
    def __init__(
        self,
        slice_name: SliceName,
        factuality: FakePediaFactuality,
        path: PathConfig,
        seed: int,
    ):
        self.slice_name = slice_name
        self.factuality = factuality
        self.data_file = path.fake_pedia_file
        self.rng = np.random.default_rng(seed)
        self.is_factual = factuality.is_factual()
        self.surfacer: FakePediaInstanceSurfacer = self._create_surfacer()

    def load(self) -> FakePediaDataSlice:
        instances = []
        for md in [FakePediaMetaData(**kwargs) for kwargs in load_json(self.data_file)]:
            label_order = self.rng.permutation(list(md.get_answer_choices().keys()))
            instance = FakePediaInstance(
                text=self.surfacer(md, self.is_factual, label_order=label_order),
                is_factual=self.is_factual,
                meta_data=md,
            )
            instances.append(instance)
        return FakePediaDataSlice(
            name=self.slice_name,
            dataset_name=DatasetName.FAKE_PEDIA,
            factuality=self.factuality,
            instances=instances,
        )

    def _create_surfacer(self) -> FakePediaInstanceSurfacer:
        return FakePediaInstanceSurfacer(
            prefix="",
            surfacer_separator="\n",
            prefix_surfacer=None,
            fact_paragraph_surfacer=FactParagraphSurfacer(
                prefix="Facts:\n",
                is_factual=self.is_factual,
            ),
            qa_data_surfacer=FakePediaQADataSurfacer(
                prefix="\nQuery: ",
                query_answer_separator=":\n",
                answer_choice_separator="\n",
                answer_choice_formatter="{}: {}",
            ),
            suffix_surfacer=None,
        )


@dataclass
class FakePediaSliceManager(DataSliceManager):
    factuality: FakePediaFactuality
    path: PathConfig
    seed: int

    def load(self, *_, **__) -> DataSlice:
        return FakePediaLoader(self.name, self.factuality, self.path, self.seed).load()


class FakePediaDatasetManager(DatasetManager):
    def __init__(self, *_, path: PathConfig, cfg: FakePediaConfig, **__):
        slices = []
        for factuality in FakePediaFactuality:
            data_slice = FakePediaSliceManager(
                name=f"{factuality.value}",
                factuality=factuality,
                path=path,
                seed=cfg.seed_for_answer_ordering,
            )
            slices.append(data_slice)
        super().__init__(cfg=cfg, data_slices=slices)
