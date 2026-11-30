"""Generator sygnałów wzorcowych do testów.

Dla tych sygnałów poprawny wynik pomiaru jest znany z góry, więc służą
do sprawdzania analizatorów.

Konwencja w całym projekcie: sygnał wielokanałowy to tablica o kształcie
(liczba próbek, liczba kanałów). Kolumna 0 to kanał lewy, kolumna 1 prawy.
Funkcje poniżej zwracają sygnał mono (tablica 1D); stereo() skleja dwa kanały.
"""

import numpy as np


def _time_axis(duration_s, samplerate):
    """Czasy kolejnych próbek w sekundach: 0, 1/fs, 2/fs, ..."""
    n = int(round(duration_s * samplerate))
    return np.arange(n) / samplerate


def sine(freq_hz, amplitude, duration_s, samplerate, phase_rad=0.0):
    """Sinus o zadanej częstotliwości i amplitudzie szczytowej.

    Wartości oczekiwane: peak = amplitude, RMS = amplitude / sqrt(2),
    czyli RMS jest o 3,01 dB niższy od peaku.
    """
    t = _time_axis(duration_s, samplerate)
    return amplitude * np.sin(2 * np.pi * freq_hz * t + phase_rad)


def square(freq_hz, amplitude, duration_s, samplerate):
    """Fala prostokątna: połowę okresu +amplitude, połowę -amplitude.

    Peak i RMS są równe, więc crest factor wynosi 0 dB.
    Przy całkowitej liczbie próbek na okres (np. 1 kHz przy 48 kHz)
    nie ma ani jednej próbki o wartości 0.
    """
    t = _time_axis(duration_s, samplerate)
    phase = (freq_hz * t) % 1.0
    return np.where(phase < 0.5, amplitude, -amplitude)


def silence(duration_s, samplerate):
    """Cisza: same zera. Peak i RMS wynoszą -inf dBFS."""
    return np.zeros(int(round(duration_s * samplerate)))


def white_noise(rms, duration_s, samplerate, seed=0):
    """Szum biały o zadanym poziomie RMS (liniowo).

    Równa gęstość mocy w całym paśmie.
    seed ustala generator losowy, żeby test dawał zawsze ten sam sygnał.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(round(duration_s * samplerate)))
    return x * (rms / np.sqrt(np.mean(x ** 2)))


def pink_noise(rms, duration_s, samplerate, seed=0):
    """Szum różowy o zadanym poziomie RMS (liniowo).

    Równa moc w każdej oktawie. Powstaje z szumu białego: amplituda widma
    jest dzielona przez sqrt(f),
    więc moc maleje jak 1/f.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * samplerate))
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, d=1.0 / samplerate)
    freqs[0] = freqs[1]  # unikamy dzielenia przez zero dla składowej stałej
    x = np.fft.irfft(spectrum / np.sqrt(freqs), n)
    x -= np.mean(x)
    return x * (rms / np.sqrt(np.mean(x ** 2)))


def demo_song(samplerate=44100, seed=7):
    """Krótki syntetyczny "utwór" do pokazów i testów interfejsu (ok. 40 s, stereo).

    Ciche intro z szumem, potem bit (stopa 55 Hz, hi-hat z szumu, akord padu
    szerzej w stereo), cichsze outro. Przy okazji ma fragment w przeciwfazie,
    żeby było co zobaczyć na wykresie korelacji.
    """
    rng = np.random.default_rng(seed)
    fs = samplerate

    def beat(seconds, pad_width):
        n = int(seconds * fs)
        t = np.arange(n) / fs
        drums = np.zeros(n)
        for start in np.arange(0, seconds, 0.5):  # stopa co pół sekundy (120 BPM)
            i = int(start * fs)
            k = np.arange(min(int(0.4 * fs), n - i)) / fs
            drums[i:i + len(k)] += 0.6 * np.sin(2 * np.pi * 55 * k) * np.exp(-k * 8)
        for start in np.arange(0.25, seconds, 0.5):  # hi-hat na offbeacie
            i = int(start * fs)
            m = min(int(0.05 * fs), n - i)
            drums[i:i + m] += 0.15 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.01 * fs))
        swell = 0.6 + 0.4 * np.sin(2 * np.pi * 0.25 * t)
        pad_l = 0.05 * swell * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 329.6 * t))
        pad_r = 0.05 * swell * (np.sin(2 * np.pi * 277.2 * t + pad_width) + np.sin(2 * np.pi * 329.6 * t))
        return np.column_stack([drums + pad_l, drums + pad_r])

    intro = np.column_stack([0.02 * rng.standard_normal(int(6 * fs))] * 2)
    body = beat(24, pad_width=1.0)
    phase_problem = beat(4, pad_width=1.0)
    phase_problem[:, 1] *= -1  # 4 s z prawym kanałem w przeciwfazie
    outro = 0.15 * beat(6, pad_width=1.0)
    return np.concatenate([intro, body, phase_problem, outro])


def stereo(left, right):
    """Skleja dwa kanały mono w sygnał stereo o kształcie (próbki, 2)."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape or left.ndim != 1:
        raise ValueError("Kanały L i R muszą być jednowymiarowe i mieć tę samą długość.")
    return np.column_stack([left, right])


def write_wav(path, signal, samplerate, subtype="FLOAT"):
    """Zapisuje sygnał do pliku WAV (wymaga biblioteki soundfile).

    subtype to format próbek:
    "PCM_16" (16 bit), "PCM_24" (24 bit) albo "FLOAT" (32 bit float).
    """
    import soundfile as sf

    sf.write(path, np.asarray(signal, dtype=np.float64), samplerate, subtype=subtype)
