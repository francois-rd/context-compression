from dataclasses import dataclass

PiqaLabel = str


@dataclass
class PiqaMetaData:
    goal: str
    sol1: str
    sol2: str

    def get_answer_choices(self) -> dict[PiqaLabel, str]:
        return dict(A=self.sol1, B=self.sol2)


@dataclass
class PiqaInstance:
    text: str
    correct_label: PiqaLabel
    meta_data: PiqaMetaData
