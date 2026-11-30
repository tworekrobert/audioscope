"""Raport gotowości utworu do publikacji na platformach streamingowych.

Moduł odczytuje zmierzone wartości (głośność, true peak, szczyt próbek,
korelacja) i odpowiada na konkretne pytania:
  - o ile serwis ściszy (albo podgłośni) utwór,
  - czy szczyty mieszczą się w zaleceniach serwisu,
  - czy w nagraniu są przestery (próbki na 0 dBFS),
  - czy i gdzie korelacja kanałów spada poniżej zera (straty po zsumowaniu do mono).

Raport niczego nie mierzy sam. Korzysta wyłącznie z pomiarów sprawdzonych
w eksperymentach E1-E4, więc jego poprawność wynika z ich
poprawności i z poprawności wartości docelowych podanych przez serwisy.

Wartości docelowe:
  - Spotify: oficjalna dokumentacja (official=True),
  - YouTube i Apple Music: serwisy nie publikują wartości; użyto wartości
    orientacyjnych z niezależnych pomiarów (official=False), co raport
    wyraźnie zaznacza.
Widmo nie jest oceniane automatycznie: nie istnieje norma, która określa,
jak powinno wyglądać widmo masteru. Zostaje narzędziem do oceny przez słuch
i oko realizatora.
"""

import math
from dataclasses import dataclass

import numpy as np

# Statusy pozycji raportu
OK = "OK"
WARNING = "UWAGA"
INFO = "INFO"


@dataclass(frozen=True)
class PlatformProfile:
    name: str
    target_lufs: float
    max_true_peak_dbtp: float  # zalecany limit true peak
    loud_master_true_peak_dbtp: float  # limit dla masterów głośniejszych niż cel (Spotify)
    turns_up: bool | None  # czy serwis podgłaśnia cichsze utwory (None: serwis tego nie publikuje)
    official: bool  # czy wartości pochodzą z oficjalnej dokumentacji
    source: str


PROFILES = {
    "spotify": PlatformProfile(
        name="Spotify", target_lufs=-14.0, max_true_peak_dbtp=-1.0,
        loud_master_true_peak_dbtp=-2.0, turns_up=True, official=True,
        source="Spotify for Artists: Loudness normalization (tryb domyślny Normal)",
    ),
    "youtube": PlatformProfile(
        name="YouTube", target_lufs=-14.0, max_true_peak_dbtp=-1.0,
        loud_master_true_peak_dbtp=-1.0, turns_up=False, official=False,
        source="wartość orientacyjna z niezależnych pomiarów; YouTube nie publikuje specyfikacji",
    ),
    "apple": PlatformProfile(
        name="Apple Music", target_lufs=-16.0, max_true_peak_dbtp=-1.0,
        loud_master_true_peak_dbtp=-1.0, turns_up=None, official=False,
        source="wartość orientacyjna (Sound Check, zgodna z AES TD1008); Apple nie publikuje "
               "specyfikacji ani tego, czy podgłaśnia cichsze utwory",
    ),
}

CLIP_LEVEL_DBFS = -0.01  # próbki praktycznie na 0 dBFS traktujemy jako możliwy przester


@dataclass(frozen=True)
class ReportItem:
    category: str
    status: str
    message: str


@dataclass(frozen=True)
class PlatformResult:
    profile: PlatformProfile
    gain_db: float  # zmiana głośności przez serwis (ujemna = ściszenie)
    level_after_lufs: float
    true_peak_limit_dbtp: float
    true_peak_ok: bool


def platform_gain(profile, integrated_lufs, true_peak_dbtp):
    """Zmiana głośności, jaką zastosuje serwis (w dB).

    Utwór głośniejszy od celu jest ściszany do celu. Cichszy jest podgłaśniany
    tylko w serwisach, o których wiadomo, że to robią (turns_up=True), i tylko
    tyle, żeby true peak nie przekroczył limitu (tak opisuje to Spotify: utwór
    o -20 LUFS i szczycie -5 dB zostanie podniesiony tylko do -16 LUFS).
    """
    if not math.isfinite(integrated_lufs):
        return 0.0
    gain = profile.target_lufs - integrated_lufs
    if gain > 0:
        if profile.turns_up is not True:
            return 0.0
        headroom = profile.max_true_peak_dbtp - true_peak_dbtp
        gain = max(0.0, min(gain, headroom))
    return gain


def evaluate_platform(profile, integrated_lufs, true_peak_dbtp):
    gain = platform_gain(profile, integrated_lufs, true_peak_dbtp)
    louder_than_target = math.isfinite(integrated_lufs) and integrated_lufs > profile.target_lufs
    limit = profile.loud_master_true_peak_dbtp if louder_than_target else profile.max_true_peak_dbtp
    return PlatformResult(
        profile=profile,
        gain_db=gain,
        level_after_lufs=integrated_lufs + gain if math.isfinite(integrated_lufs) else integrated_lufs,
        true_peak_limit_dbtp=limit,
        true_peak_ok=true_peak_dbtp <= limit,
    )


def negative_correlation_segments(times_s, correlation_series, window_s, threshold=0.0):
    """Fragmenty (początek, koniec) w sekundach, w których korelacja jest poniżej progu.

    times_s to początki kolejnych okien. Sąsiednie okna są łączone w jeden fragment.
    """
    series = np.asarray(correlation_series, dtype=float)
    below = np.where(np.isfinite(series), series < threshold, False)
    segments = []
    start = None
    for t, flag in zip(times_s, below):
        if flag and start is None:
            start = float(t)
        elif not flag and start is not None:
            segments.append((start, float(t)))
            start = None
    if start is not None:
        segments.append((start, float(times_s[-1]) + window_s))
    return segments


def _fmt_db(value, unit):
    if not math.isfinite(value):
        return f"{'-' if value < 0 else '+'}inf {unit}"
    return f"{value:+.1f} {unit}" if unit == "dB" else f"{value:.1f} {unit}"


def _fmt_time(seconds):
    minutes, sec = divmod(seconds, 60)
    return f"{int(minutes)}:{sec:04.1f}"


def readiness_report(report, profiles=None):
    """Lista pozycji raportu dla wyników pełnej analizy (report.AnalysisReport)."""
    profiles = list(PROFILES.values()) if profiles is None else profiles
    loud, level, stereo, tp = report.loudness, report.level, report.stereo, report.true_peak
    integrated = loud.integrated_lufs
    true_peak = tp.max_dbtp
    sample_peak = float(np.max(level.peak_dbfs))
    items = []

    if not math.isfinite(integrated):
        items.append(ReportItem("Głośność", WARNING,
                                "Nagranie jest ciche lub puste: brak fragmentów powyżej -70 LUFS."))
        return items

    items.append(ReportItem("Głośność", INFO, f"Głośność zintegrowana: {integrated:.1f} LUFS."))
    exceeded = []
    for profile in profiles:
        result = evaluate_platform(profile, integrated, true_peak)
        note = "" if profile.official else " (wartość orientacyjna)"
        if result.gain_db < -0.05:
            text = (f"{profile.name}{note}: utwór zostanie ściszony o {-result.gain_db:.1f} dB "
                    f"do {profile.target_lufs:.0f} LUFS.")
        elif result.gain_db > 0.05:
            text = (f"{profile.name}{note}: utwór zostanie podgłośniony o {result.gain_db:.1f} dB "
                    f"(do {result.level_after_lufs:.1f} LUFS).")
        elif integrated < profile.target_lufs - 0.05:
            quieter = (f"{profile.name}{note}: utwór jest o {profile.target_lufs - integrated:.1f} dB "
                       f"cichszy od {profile.target_lufs:.0f} LUFS")
            if profile.turns_up is None:
                text = quieter + "; serwis nie podaje, czy podgłaśnia cichsze utwory."
            elif profile.turns_up:
                text = quieter + " i nie zostanie podgłośniony, bo true peak nie ma zapasu do limitu."
            else:
                text = quieter + " i nie zostanie podgłośniony (serwis tylko ścisza)."
        else:
            text = f"{profile.name}{note}: głośność odpowiada wartości docelowej."
        items.append(ReportItem("Głośność", INFO, text))
        if not result.true_peak_ok:
            star = "" if profile.official else "*"
            exceeded.append(f"{profile.name}{star} ({result.true_peak_limit_dbtp:.0f} dBTP)")

    # True peak: jedna pozycja dla wszystkich serwisów (ten sam problem, różne limity)
    if exceeded:
        text = f"True peak {true_peak:+.1f} dBTP przekracza zalecenia: {', '.join(exceeded)}."
        if any(not p.official for p in profiles):
            text += " (* wartość orientacyjna)"
        if true_peak > 0:
            text += (" Szczyt powyżej 0 dBTP: przester po konwersji na analog "
                     "lub po kompresji stratnej (np. Ogg Vorbis, AAC).")
        items.append(ReportItem("True peak", WARNING, text))
    else:
        items.append(ReportItem("True peak", OK,
                                f"True peak {true_peak:+.1f} dBTP mieści się w zaleceniach wszystkich serwisów."))

    if sample_peak >= CLIP_LEVEL_DBFS:
        items.append(ReportItem("Przester", WARNING,
                                f"Szczyt próbek {sample_peak:.2f} dBFS: próbki na granicy pełnej skali, "
                                "możliwe obcięcie sygnału."))
    else:
        items.append(ReportItem("Przester", OK,
                                f"Szczyt próbek {sample_peak:.2f} dBFS, brak próbek na 0 dBFS."))

    if stereo.is_stereo:
        segments = negative_correlation_segments(
            stereo.times_s, stereo.correlation_series, stereo.window_s)
        if segments:
            spans = ", ".join(f"{_fmt_time(a)}–{_fmt_time(b)}" for a, b in segments[:5])
            more = f" i {len(segments) - 5} innych" if len(segments) > 5 else ""
            items.append(ReportItem("Mono", WARNING,
                                    f"Korelacja poniżej 0 w: {spans}{more}. W tych miejscach "
                                    "część dźwięku może zniknąć po zsumowaniu do mono."))
        else:
            items.append(ReportItem("Mono", OK, "Korelacja nigdzie nie spada poniżej 0."))
        items.append(ReportItem("Mono", INFO,
                                f"Korelacja całego nagrania {stereo.correlation:.2f}, "
                                f"balans {stereo.balance_db:+.1f} dB (+ = lewy)."))
    else:
        items.append(ReportItem("Mono", INFO, "Plik mono: ocena zgodności z mono nie dotyczy."))

    items.append(ReportItem("Widmo", INFO,
                            "Widmo nie jest oceniane automatycznie (brak normy); "
                            "sprawdź je na wykresie w wybranych miejscach utworu."))
    return items
