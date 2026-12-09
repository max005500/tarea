"""Spectral and polarity-integration features for 100 ms event windows."""

import numpy as np


SPECTRAL_SPEC = {
    "version": "event-count-bandpower-v1",
    "duration_us": 100000,
    "bin_us": 1000,
    "bands_hz": [10, 20, 40, 80, 160, 320, 500],
    "channels": ["ON", "OFF"],
    "transform": "log1p_one_sided_power",
}
SPECTRAL_SIZE = 12

PHYSICS_SPECTRAL_SPEC = {
    "version": "event-fourier-physics-v1",
    "duration_us": 100000,
    "frequencies_hz": list(range(10, 501, 10)),
    "bands_hz": [10, 20, 30, 40, 60, 90, 150, 260, 500],
    "channels": ["ON", "OFF"],
    "spectral": "log1p_one_sided_event_dft_power_100_squared",
    "relative_power_floor": 1e-24,
    "summary": ["entropy_normalized", "centroid_hz_over_500"],
    "physics": "log1p_variance_of_1ms_cumulative_on_minus_off_C1",
}
PHYSICS_SPECTRAL_SIZE = 21


class SpectralAccumulator:
    def __init__(self, duration_us):
        if duration_us != SPECTRAL_SPEC["duration_us"]:
            raise ValueError("Se requiere una ventana de 100 ms.")
        self.duration_us = duration_us
        self.counts = np.zeros((2, duration_us // SPECTRAL_SPEC["bin_us"]), dtype=np.int64)

    def update(self, times_us, polarity):
        times = np.asarray(times_us)
        polarity = np.asarray(polarity)
        if times.ndim != 1 or polarity.shape != times.shape:
            raise ValueError("Tiempos y polaridades espectrales incompatibles.")
        if (not np.isfinite(times).all() or np.any(times < 0) or np.any(times >= self.duration_us)
                or not np.isin(polarity, (-1, 1)).all()):
            raise ValueError("Tiempos o polaridades espectrales inválidos.")
        bins = (times // SPECTRAL_SPEC["bin_us"]).astype(np.int64)
        for channel, sign in enumerate((1, -1)):
            self.counts[channel] += np.bincount(bins[polarity == sign], minlength=self.counts.shape[1])

    def features(self):
        if not self.counts.sum():
            raise ValueError("Se requiere al menos un evento.")
        n = self.counts.shape[1]
        fft = np.fft.rfft(self.counts, axis=1)
        power = (np.abs(fft) / n) ** 2
        power[:, 1:-1] *= 2
        frequencies = np.fft.rfftfreq(n, d=SPECTRAL_SPEC["bin_us"] / 1e6)
        edges = SPECTRAL_SPEC["bands_hz"]
        values = []
        for channel in power:
            for i, (low, high) in enumerate(zip(edges, edges[1:])):
                mask = (frequencies >= low) & (frequencies <= high if i == len(edges) - 2
                                               else frequencies < high)
                values.append(np.log1p(channel[mask].sum()))
        return np.asarray(values, dtype=np.float32)


def spectral_features(times_us, polarity, duration_us):
    """Return log band power, ON first then OFF, with DC excluded."""
    accumulator = SpectralAccumulator(duration_us)
    accumulator.update(times_us, polarity)
    return accumulator.features()


class PhysicsSpectralAccumulator:
    def __init__(self, duration_us):
        self.accumulator = SpectralAccumulator(duration_us)
        self.frequencies = np.asarray(PHYSICS_SPECTRAL_SPEC["frequencies_hz"], dtype=np.float64)
        self.fourier = np.zeros((2, len(self.frequencies)), dtype=np.complex128)

    def update(self, times_us, polarity):
        times = np.asarray(times_us)
        polarity = np.asarray(polarity)
        self.accumulator.update(times, polarity)
        for channel, sign in enumerate((1, -1)):
            channel_times = times[polarity == sign].astype(np.float64) / 1e6
            for start in range(0, len(channel_times), 2048):
                phase = np.outer(channel_times[start:start + 2048], self.frequencies)
                self.fourier[channel] += np.exp(-2j * np.pi * phase).sum(axis=0)

    def features(self):
        if not self.accumulator.counts.sum():
            raise ValueError("Se requiere al menos un evento.")
        edges = PHYSICS_SPECTRAL_SPEC["bands_hz"]
        powers, summaries = [], []
        for channel, fourier in enumerate(self.fourier):
            power = 2 * np.abs(fourier) ** 2 / 100 ** 2
            # Discard cancellation noise below 1e-12 of the DC amplitude.
            floor = PHYSICS_SPECTRAL_SPEC["relative_power_floor"] * (
                self.accumulator.counts[channel].sum() / 100) ** 2
            if power.sum() <= floor:
                power.fill(0)
            for i, (low, high) in enumerate(zip(edges, edges[1:])):
                mask = ((self.frequencies >= low)
                        & (self.frequencies <= high if i == len(edges) - 2
                           else self.frequencies < high))
                powers.append(np.log1p(power[mask].sum()))
            total = power.sum()
            if total > 0:
                weights = power / total
                positive = weights > 0
                entropy = -np.sum(weights[positive] * np.log(weights[positive])) / np.log(len(weights))
                centroid = np.dot(weights, self.frequencies) / self.frequencies[-1]
                summaries.extend((entropy, centroid))
            else:
                summaries.extend((0., 0.))
        counts = self.accumulator.counts
        integrated = np.cumsum(counts[0] - counts[1], dtype=np.float64)
        physics = np.log1p(np.var(integrated))
        return np.asarray(powers + summaries + [physics], dtype=np.float32)


def physics_spectral_features(times_us, polarity, duration_us):
    """Direct event-time Fourier features and an uncalibrated ON−OFF proxy."""
    accumulator = PhysicsSpectralAccumulator(duration_us)
    accumulator.update(times_us, polarity)
    return accumulator.features()
