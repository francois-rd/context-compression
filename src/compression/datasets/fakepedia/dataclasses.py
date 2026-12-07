from dataclasses import dataclass
from typing import Union
from enum import Enum

FakePediaLabel = str
FakePediaTerm = str
ParaRelID = str


class LemmaType(Enum):
    AIR_ORIGINALLY = "air-on-originally"
    BASED_IN = "based-in"
    CITIZEN_IS_OF = "is-citizen-of"
    CITIZEN_OF = "citizen-of"
    CITIZENSHIP_HAVE = "have-citizenship-of"
    CITIZENSHIP_HOLD = "hold-citizenship-of"
    CONTINENT_BELONG = "belong-to-continent"
    CONTINENT_PART = "part-of-continent"
    CREATE = "create-by"
    DEBUT_ON = "debut-on"
    DEBUT_TO_ON = "to-debut-on"
    DEVELOP = "develop-by"
    DEVELOP_PRODUCT = "product-develope-by"
    EMPLOYED_BY = "employed-by"
    EMPLOYED_WHO_BY = "who-employed-by"
    HEAD_QUARTER = "headquarter"
    HEAD_QUARTER_IN = "headquarters-in"
    HEAD_QUARTER_IS = "is-headquarter"
    LEGAL_TERM = "legal-term"
    LOCATE = "locate"
    LOCATE_IN = "located-in"
    MOTHER_TONGUE = "mother-tongue"
    NATIVE = "native"
    OFFICIAL_LANGUAGE = "the-official-language"
    OFFICIAL_RELIGION = "official-religion"
    ORIGINATE_IN = "that-originate-in"
    PREMIERE_ON = "premiere-on"
    PRODUCE = "produce-by"
    PRODUCT_IS_OF = "is-product-of"
    PRODUCT_OF = "product-of"
    PRODUCT_MANUFACTURE = "product-manufacture-by"
    PRODUCT_RELEASE = "product-release-by"
    WORK_IN_FIELD = "work-in-field"
    WORKS_FOR = "works-for"
    WORKS_WHO_FOR = "who-works-for"

    def negate(self, coda: str) -> str:
        if self == LemmaType.AIR_ORIGINALLY:
            return self._do_negate(
                coda, "was originally aired on", "was not originally aired on"
            )
        elif self == LemmaType.BASED_IN:
            return self._do_negate(coda, "is based in", "is not based in")
        elif self == LemmaType.CITIZEN_IS_OF:
            return self._do_negate(coda, "is a citizen of", "is not a citizen of")
        elif self == LemmaType.CITIZEN_OF:
            return self._do_negate(coda, "is a citizen of", "is not a citizen of")
        elif self == LemmaType.CITIZENSHIP_HAVE:
            return self._do_negate(
                coda,
                "has the same citizenship as",
                "does not have the same citizenship as",
            )
        elif self == LemmaType.CITIZENSHIP_HOLD:
            return self._do_negate(
                coda,
                "holds the same citizenship as",
                "does not hold the same citizenship as",
            )
        elif self == LemmaType.CONTINENT_BELONG:
            return self._do_negate(
                coda,
                "belong to the same continent",
                "do not belong to the same continent",
            )
        elif self == LemmaType.CONTINENT_PART:
            return self._do_negate(
                coda,
                "are part of the same continent",
                "are not part of the same continent",
            )
        elif self == LemmaType.CREATE:
            return self._do_negate(coda, "is created by", "is not created by")
        elif self == LemmaType.DEBUT_ON:
            return self._do_negate(coda, "debuted on", "did not debut on")
        elif self == LemmaType.DEBUT_TO_ON:
            return self._do_negate(coda, "is to debut on", "is not to debut on")
        elif self == LemmaType.DEVELOP:
            return self._do_negate(coda, "is developed by", "is not developed by")
        elif self == LemmaType.DEVELOP_PRODUCT:
            return self._do_negate(
                coda, "is a product developed by", "is not a product developed by"
            )
        elif self == LemmaType.EMPLOYED_BY:
            return self._do_negate(coda, "is employed by", "is not employed by")
        elif self == LemmaType.EMPLOYED_WHO_BY:
            return self._do_negate(coda, "is employed by", "is not employed by")
        elif self == LemmaType.HEAD_QUARTER:
            return self._do_negate(
                coda,
                "is in the same place as the headquarter of",
                "is not in the same place as the headquarter of",
            )
        elif self == LemmaType.HEAD_QUARTER_IN:
            return self._do_negate(
                coda,
                "are in the same place as the headquarters of",
                "are not in the same place as the headquarters of",
            )
        elif self == LemmaType.HEAD_QUARTER_IS:
            return self._do_negate(
                coda, "is headquartered in", "is not headquartered in"
            )
        elif self == LemmaType.LEGAL_TERM:
            return self._do_negate(coda, "is a legal term in", "is not a legal term in")
        elif self == LemmaType.LOCATE:
            return self._do_negate(coda, "is located in", "is not located in")
        elif self == LemmaType.LOCATE_IN:
            return self._do_negate(coda, "is located in", "is not located in")
        elif self == LemmaType.MOTHER_TONGUE:
            return self._do_negate(coda, "is the same as", "is not the same as")
        elif self == LemmaType.NATIVE:
            return self._do_negate(coda, "is the same", "is not the same")
        elif self == LemmaType.OFFICIAL_LANGUAGE:
            return self._do_negate(
                coda,
                "have the same official language",
                "do not have the same official language",
            )
        elif self == LemmaType.OFFICIAL_RELIGION:
            return self._do_negate(
                coda,
                "official religion is the same as",
                "official religion is not the same as",
            )
        elif self == LemmaType.ORIGINATE_IN:
            return self._do_negate(
                coda, "originated in same place", "did not originate in same place"
            )
        elif self == LemmaType.PREMIERE_ON:
            return self._do_negate(
                coda, "premiered on the same", "did not premiere on the same"
            )
        elif self == LemmaType.PRODUCE:
            return self._do_negate(coda, "is produced by", "is not produced by")
        elif self == LemmaType.PRODUCT_IS_OF:
            return self._do_negate(coda, "is a product of", "is not a product of")
        elif self == LemmaType.PRODUCT_OF:
            return self._do_negate(coda, "is a product of", "is not a product of")
        elif self == LemmaType.PRODUCT_MANUFACTURE:
            return self._do_negate(
                coda, "is a product manufactured by", "is not a product manufactured by"
            )
        elif self == LemmaType.PRODUCT_RELEASE:
            return self._do_negate(
                coda, "is a product created by", "is not a product created by"
            )
        elif self == LemmaType.WORK_IN_FIELD:
            return self._do_negate(
                coda, "work in the same field", "do not work in the same field"
            )
        elif self == LemmaType.WORKS_FOR:
            return self._do_negate(
                coda, "works for the same", "does not work for the same"
            )
        elif self == LemmaType.WORKS_WHO_FOR:
            return self._do_negate(
                coda, "works for the same", "does not work for the same"
            )
        else:
            raise ValueError(f"Unsupported: {self}")

    @staticmethod
    def _do_negate(coda: str, old: str, new: str) -> str:
        assert old in coda
        return coda.replace(old, new)


@dataclass
class FakePediaMetaData:
    subject: FakePediaTerm
    rel_lemma: LemmaType
    object: FakePediaTerm
    rel_p_id: ParaRelID
    query: str
    fact_paragraph: str | None
    fact_parent: Union["FakePediaMetaData", None]
    intermediate_paragraph: str | None

    def __post_init__(self):
        self.rel_lemma = LemmaType(self.rel_lemma)
        if self.fact_parent is not None:
            self.fact_parent = FakePediaMetaData(**self.fact_parent)  # noqa

    def get_answer_choices(self) -> dict[FakePediaLabel, FakePediaTerm]:
        return dict(A=self.object, B=self.fact_parent.object)


@dataclass
class FakePediaInstance:
    text: str
    is_factual: bool
    meta_data: FakePediaMetaData
