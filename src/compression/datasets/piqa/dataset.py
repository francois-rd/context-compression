from dataclasses import dataclass, field
from typing import Any

from ...core import PromptKey
from ...io import PathConfig, load_dataclass_jsonl, load_lines

from ..base import (
    DatasetConfig,
    DatasetManager,
    DatasetName,
    DataSlice,
    DataSliceManager,
    Instance,
    SliceName,
)

from .dataclasses import PiqaInstance, PiqaLabel, PiqaMetaData
from .surfacer import PiqaInstanceSurfacer, PiqaQADataSurfacer


@dataclass
class PiqaConfig(DatasetConfig):
    pass


@dataclass
class PiqaWrapperForInstance(Instance):
    meta_data: PiqaMetaData = field(default=None)

    def is_correct(self, llm_answer: Any) -> bool:
        if not isinstance(llm_answer, PiqaLabel):
            raise ValueError(
                f"Instance {self.instance_id}: llm output is not a Label: {llm_answer}"
            )
        label: PiqaLabel | None = self.flow_through_data.get("correct_label", None)
        if label is None:
            raise ValueError(f"Instance {self.instance_id}: missing correct label.")
        return label.strip() == str(llm_answer).strip()


class PiqaDataSlice(DataSlice):
    def __init__(
        self, name: SliceName, dataset_name: DatasetName, instances: list[PiqaInstance]
    ):
        wrapped = []
        for i, instance in enumerate(instances):
            wrapper = PiqaWrapperForInstance(
                instance_id=f"{name}_{i}",
                core_text=instance.text,
                flow_through_data=dict(
                    answer_choices=instance.meta_data.get_answer_choices(),
                    correct_label=instance.correct_label,
                ),
                meta_data=instance.meta_data,
            )
            wrapped.append(wrapper)
        super().__init__(name, dataset_name, wrapped)

    def get_prompt_key(self) -> PromptKey:
        return f"{self.dataset_name.value.lower()}"


class PiqaLoader:
    def __init__(self, slice_name: SliceName, path: PathConfig):
        self.slice_name = slice_name
        self.path = path
        self.surfacer: PiqaInstanceSurfacer = self._create_surfacer()

    def load(self) -> PiqaDataSlice:
        instances = []
        meta_data = load_dataclass_jsonl(self.path.piqa_input_file, t=PiqaMetaData)
        labels = load_lines(self.path.piqa_output_file, lambda x: x.strip())
        assert len(meta_data) == len(labels)
        for md, label in zip(meta_data, labels):
            if md.goal.strip()[-1] != "?":
                # This removes low-quality uninformative goals like "dresser".
                continue
            instance = PiqaInstance(
                text=self.surfacer(md), correct_label=label, meta_data=md
            )
            instances.append(instance)
        return PiqaDataSlice(
            name=self.slice_name,
            dataset_name=DatasetName.PIQA,
            instances=instances,
        )

    @staticmethod
    def _create_surfacer() -> PiqaInstanceSurfacer:
        return PiqaInstanceSurfacer(
            prefix="",
            surfacer_separator="\n",
            prefix_surfacer=None,
            qa_data_surfacer=PiqaQADataSurfacer(
                prefix="\nGoal: ",
                goal_answer_separator="\n",
                answer_choice_separator="\n",
                answer_choice_formatter="{}: {}",
            ),
            suffix_surfacer=None,
        )


@dataclass
class PiqaSliceManager(DataSliceManager):
    path: PathConfig

    def load(self, *_, **__) -> DataSlice:
        return PiqaLoader(self.name, self.path).load()


class PiqaDatasetManager(DatasetManager):
    def __init__(self, *_, path: PathConfig, cfg: PiqaConfig, **__):
        slices = []
        for slice_name in ["valid"]:
            slices.append(PiqaSliceManager(name=slice_name, path=path))
        super().__init__(cfg=cfg, data_slices=slices)
