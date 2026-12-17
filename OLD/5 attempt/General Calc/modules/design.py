"""Расчёт основного варианта от выбора углов до проверенных решёток."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ROTOR_AREA_RATIO, SearchSettings
from .geometry.cascade import profile_quality_reports
from .geometry.vinogradov import main_sections
from .requirements import project_checks
from .selection import (
    measure_vinogradov_section,
    search_angle_pairs,
    stack_rotors,
    vinogradov_inputs,
)
from .thermo.gas import Bad
from .thermo.losses import drawing_schedule


@dataclass(frozen=True)
class Design:
    state: dict
    channel: dict
    radials: list
    trials: pd.DataFrame
    counts: dict
    sections: dict
    profiles: dict
    stacking: pd.DataFrame
    profile_checks: pd.DataFrame
    taper_checks: pd.DataFrame

    @property
    def requirements(self):
        return project_checks(self.state, self.channel, self.radials, self.profiles)


def calculate_design(settings: SearchSettings, parameters: pd.DataFrame, counts: dict) -> Design:
    """Сечения в parameters индексируются по венцу и номеру от 0 до 4."""
    counts = counts.copy()
    state, channel, radials, trials = search_angle_pairs(settings)
    reference = vinogradov_inputs(state, radials, channel, parameters, counts)
    sections = main_sections(reference, parameters, ROTOR_AREA_RATIO)
    profiles = {key: measure_vinogradov_section(section, reference[key]) for key, section in sections.items()}
    stacking = stack_rotors(profiles)
    checks, taper = profile_quality_reports(profiles)
    if not taper[["Площади убывают", "Цель достигнута"]].all().all():
        raise Bad("Нарушен закон площадей РК. У втулки требуется удвоенная площадь периферии.")
    if not taper[["Входные кромки убывают", "Выходные кромки убывают"]].all().all():
        raise Bad("На обоих РК диаметры обеих кромок должны уменьшаться от втулки к периферии.")
    axial_gaps = drawing_schedule(channel, profiles)["Мин. осевой зазор по профилям, мм"].iloc[:-1]
    if not (axial_gaps > 0).all():
        raise Bad("Нарушен осевой зазор между соседними венцами.")
    for stage, radial in zip(state["stages"], radials, strict=True):
        np.testing.assert_allclose(radial["inlet"].alpha, stage["a1"], rtol=0.0, atol=1e-8)
    return Design(state, channel, radials, trials, counts, sections, profiles, stacking, checks, taper)
