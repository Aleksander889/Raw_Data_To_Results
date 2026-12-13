from dataclasses import dataclass
from typing import Literal

import pandas as pd

type UrineSpecificGravitySG = (
    Literal["1.005", "1.010", "1.015", "1.020", "1.025"] | None
)
type LevelZeroToFive = Literal[0, 1, 2, 3, 4, 5] | None
type NormalAbnormal = Literal["normal", "abnormal"] | None
type YesNo = Literal["yes", "no"] | None
type PresentNotPresent = Literal["present", "notpresent"] | None
type GoodPoor = Literal["good", "poor"] | None
type Numeric = float | None
type Classification = Literal["ckd", "notckd"]


@dataclass(frozen=True)
class PatientFeatures:
    age: Numeric
    bp: Numeric
    sg: UrineSpecificGravitySG
    al: LevelZeroToFive
    su: LevelZeroToFive
    rbc: NormalAbnormal
    pc: NormalAbnormal
    pcc: PresentNotPresent
    ba: PresentNotPresent
    bgr: Numeric
    bu: Numeric
    sc: Numeric
    sod: Numeric
    pot: Numeric
    hemo: Numeric
    pcv: Numeric
    wbcc: Numeric
    rbcc: Numeric
    htn: YesNo
    dm: YesNo
    cad: YesNo
    appet: GoodPoor
    pe: YesNo
    ane: YesNo
    cls: Classification


@dataclass(frozen=True)
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
