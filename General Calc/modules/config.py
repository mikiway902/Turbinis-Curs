"""Входные данные цикла, выбора геометрии и конструкции дисков."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    target_W: float = 110000.0
    pi_k: float = 5.0
    Ta: float = 288.0
    pa: float = 101300.0
    Tg: float = 1250.0
    R: float = 287.4  # единая постоянная — явно принятое приближение
    eta_pc: float = 0.85
    eta_burn: float = 0.98
    eta_mech: float = 0.99
    eta_gear: float = 0.98
    sigma_in: float = 0.98
    sigma_burn: float = 0.96
    sigma_exhaust: float = 1.0
    Q_LHV: float = 43000000.0  # Дж/кг, 2014, табл. 2, с. 21
    l0: float = 14.61
    Tref: float = 288.0  # температура определения Q; T топлива принято = Tref
    g_leak: float = 0.0075
    phi: tuple[float, float] = (0.97, 0.97)
    psi: tuple[float, float] = (0.96, 0.96)
    mu: float = 0.90
    sigma_mix: float = 1.0
    delta_rel: float = 0.0
    delta_min: float = 0.00025  # рабочий радиальный зазор, м
    epsilon: float = 1.0
    Kn: float = 6.8e-6  # МПа / [(об/мин)^2 м²], 2006, с. 55–57
    sigma_project_MPa: float = 200.0  # 2006 с.57 / 2014 с.49: верх обычного предварительного интервала
    pback_ratio: float = 1.05
    phi_nozzle: float = 0.95
    flight_speed: float = 0.0
    rho_stage1: float | None = None
    rho_stage2: float | None = None

    @property
    def air_burn(self):
        return 1 - self.g_leak

    def validate(self):
        if not (0 <= self.g_leak < 1 and self.air_burn > 0):
            raise ValueError("Некорректная невозвратная утечка")
        if not (self.Q_LHV > 0 and self.l0 > 0 and self.R > 0 and self.target_W > 0):
            raise ValueError("Некорректные энергетические исходные данные")
        for rho in (self.rho_stage1, self.rho_stage2):
            if rho is not None and not 0 < rho < 1:
                raise ValueError("Реактивность должна лежать между 0 и 1")
        for key in [
            "eta_pc",
            "eta_burn",
            "eta_mech",
            "eta_gear",
            "sigma_in",
            "sigma_burn",
            "sigma_exhaust",
            "mu",
            "sigma_mix",
            "phi_nozzle",
            "epsilon",
        ]:
            if not 0 < getattr(self, key) <= 1:
                raise ValueError(key)
        for values in (self.phi, self.psi):
            if len(values) != 2 or not all(0 < v <= 1 for v in values):
                raise ValueError("Нужны два коэффициента скорости, по одному на ступень")
        if not (
            200 < self.Tref < 400
            and self.Tg > self.Ta > 200
            and self.pa > 0
            and self.pi_k > 1
            and self.pback_ratio > 1
            and self.delta_min > 0
        ):
            raise ValueError("Некорректные температуры, давления или зазор")


# Исходная геометрия чертежей на 30 700 об/мин. Параметры сохранены для
# воспроизведения этого варианта. Для рабочего расчёта см. modules.primary.
DEFAULT_CONFIG = Config(
    sigma_exhaust=0.99,
    sigma_mix=0.995,
    delta_rel=0.007,
    delta_min=0.0005,
    rho_stage1=0.19460382006761426,
    rho_stage2=0.2323782218109361,
    phi=(0.9030216288173786, 0.9290068576074574),
    psi=(0.9084671681042589, 0.9458026794857542),
)

# Михальцев, ч. 1, 2006, с. 80–82. Ориентиры для проверок профиля.
BOOK_DEFAULTS = {
    "leading_radius_over_bax": 0.035,
    "stator_te_over_throat": 0.055,
    "rotor_te_over_throat": 0.07,
    "max_thickness_stator_over_chord": 0.13,
    "max_thickness_rotor_over_chord": 0.11,
}

SUCTION_TANGENT_COUNT = 7  # Только для чертежа. Включает обе крайние касательные к спинке.

ROTOR_AREA_RATIO = 2.0  # Обязательное отношение площадей обоих РК.


@dataclass(frozen=True)
class SearchSettings:
    """Углы в градусах, высоты входа РК в мм."""

    cfg: Config
    min_rotor_inlet_mm: tuple[float, ...]
    max_opening_deg: float
    stator_axial_aspects: tuple[float, ...]
    sa1_angles: tuple[float, ...]
    sa2_angles: tuple[float, ...]
    rotor_aspects: tuple[float, ...]
    pressure_split: float
    phi: tuple[float, ...]
    reaction: tuple[float, ...]
    axial_velocity_ratios: tuple[float, ...]


@dataclass(frozen=True)
class DiskGeometry:
    """Геометрия блисков и болтов в миллиметрах."""

    bolt_count: int
    bolt_radius_mm: float
    bolt_diameter_mm: float
    hub_radii: tuple[float, ...]
    hub_widths: tuple[float, ...]
    web_widths: tuple[float, ...]
    rim_depth_mm: float
    rim_land_mm: float
