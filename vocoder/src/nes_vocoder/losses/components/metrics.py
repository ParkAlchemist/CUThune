from __future__ import annotations

import torch

from vocoder.src.nes_vocoder.losses.objective import VocoderGeneratorLossOutput, FamilyDiscriminatorLossOutput


def generator_loss_metrics(
    output: VocoderGeneratorLossOutput,
) -> dict[str, torch.Tensor | float]:
    metrics = {
        "loss_g_total": output.total.detach(),
        "loss_g_adversarial": output.adversarial.raw.detach(),
        "loss_g_feature_matching": output.feature_matching.raw.detach(),
        "loss_g_mrstft": output.mrstft.raw.detach(),
        "loss_g_waveform": output.waveform.raw.detach(),
        "loss_g_amplitude_excess": output.amplitude_excess.raw.detach(),
        "loss_g_temporal_gradient": output.temporal_gradient.raw.detach(),
        "loss_g_rms_envelope": output.rms_envelope.raw.detach(),
        "loss_g_band_power": output.band_power.raw.detach(),
        "loss_g_spectral_flatness": output.spectral_flatness.raw.detach(),
        "loss_g_dc_offset": output.dc_offset.raw.detach(),
        "loss_g_cqt_consistency": output.cqt_consistency.raw.detach(),
        "loss_g_rail_occupancy": output.rail_occupancy.raw.detach(),

        "loss_g_weighted/adversarial": output.adversarial.weighted.detach(),
        "loss_g_weighted/feature_matching": output.feature_matching.weighted.detach(),
        "loss_g_weighted/mrstft": output.mrstft.weighted.detach(),
        "loss_g_weighted/waveform": output.waveform.weighted.detach(),
        "loss_g_weighted/amplitude_excess": output.amplitude_excess.weighted.detach(),
        "loss_g_weighted/temporal_gradient": output.temporal_gradient.weighted.detach(),
        "loss_g_weighted/rms_envelope": output.rms_envelope.weighted.detach(),
        "loss_g_weighted/band_power": output.band_power.weighted.detach(),
        "loss_g_weighted/spectral_flatness": output.spectral_flatness.weighted.detach(),
        "loss_g_weighted/dc_offset": output.dc_offset.weighted.detach(),
        "loss_g_weighted/cqt_consistency": output.cqt_consistency.weighted.detach(),
        "loss_g_weighted/rail_occupancy": output.rail_occupancy.weighted.detach(),

        "loss_g_group/learned": output.learned_total.detach(),
        "loss_g_group/time_micro": output.time_micro_total.detach(),
        "loss_g_group/time_frequency": output.time_frequency_total.detach(),
        "loss_g_group/time_macro": output.time_macro_total.detach(),
        "loss_g_group/spectral_macro": output.spectral_macro_total.detach(),

        "loss_g_mrstft_spectral_convergence": output.mrstft_output.spectral_convergence.detach(),
        "loss_g_mrstft_log_magnitude": output.mrstft_output.log_magnitude.detach(),
    }

    metrics.update(generator_loss_contribution_metrics(output=output))

    for family, value in (output.adversarial_families.items()):
        metrics[f"loss_g_adversarial_{family}"] = value.detach()

    for family, value in (output.feature_matching_families.items()):
        metrics[f"loss_g_feature_matching_{family}"] = value.detach()

    for resolution in output.mrstft_output.resolutions:
        prefix = (
            "loss_g_mrstft_resolution/"
            f"fft_{resolution.fft_size}"
            f"_hop_{resolution.hop_size}"
            f"_win_{resolution.win_length}"
        )

        metrics[f"{prefix}/spectral_convergence"] = resolution.spectral_convergence.detach()
        metrics[f"{prefix}/log_magnitude"] = resolution.log_magnitude.detach()
        metrics[f"{prefix}/total"] = resolution.total.detach()
        metrics[f"{prefix}/reference_norm_mean"] = resolution.reference_norm_mean.detach()
        metrics[f"{prefix}/relative_regime_weight"] = resolution.relative_regime_weight.detach()
        metrics[f"{prefix}/floor_activation_fraction"] = resolution.floor_activation_fraction.detach()

    if output.temporal_gradient_output is not None:
        temporal_output = output.temporal_gradient_output

        metrics["loss_g_slew_envelope_mean"] = temporal_output.mean.detach()
        metrics["loss_g_slew_envelope_peak"] = temporal_output.peak.detach()

        for scale in temporal_output.scales:
            prefix = (
                "loss_g_slew_envelope_scale/"
                f"lag_{scale.lag}"
                f"_window_{scale.window_size}"
                f"_hop_{scale.hop_size}"
            )

            metrics[f"{prefix}/mean"] = scale.mean.detach()
            metrics[f"{prefix}/peak"] = scale.peak.detach()
            metrics[f"{prefix}/total"] = scale.total.detach()

    if output.rms_envelope_output is not None:
        for scale in output.rms_envelope_output.scales:
            prefix = (
                "loss_g_rms_envelope_scale/"
                f"window_{scale.window_size}"
                f"_hop_{scale.hop_size}"
            )

            metrics[prefix] = scale.loss.detach()

    if output.band_power_output is not None:
        metrics["loss_g_band_power_absolute"] = output.band_power_output.absolute.detach()
        metrics["loss_g_band_power_shape"] = output.band_power_output.shape.detach()

        for resolution in output.band_power_output.resolutions:
            prefix = (
                "loss_g_band_power_resolution/"
                f"fft_{resolution.fft_size}"
                f"_hop_{resolution.hop_size}"
                f"_win_{resolution.win_length}"
            )

            metrics[f"{prefix}/absolute"] = resolution.absolute.detach()
            metrics[f"{prefix}/shape"] = resolution.shape.detach()
            metrics[f"{prefix}/total"] = resolution.total.detach()
            metrics[f"{prefix}/activity_mean"] = resolution.activity_mean.detach()
            metrics[f"{prefix}/floor_activation_fraction"] = resolution.floor_activation_fraction.detach()

    if output.spectral_flatness_output is not None:
        for band_index, band in enumerate(output.spectral_flatness_output.bands):
            prefix = (
                "loss_g_spectral_flatness_band/"
                f"band_{band_index}"
                f"_{band.lower_frequency:g}"
                f"_{band.upper_frequency:g}"
            )

            metrics[f"{prefix}/loss"] = band.loss.detach()
            metrics[f"{prefix}/target_log_flatness"] = band.target_log_flatness.detach()
            metrics[f"{prefix}/prediction_log_flatness"] = band.prediction_log_flatness.detach()
            metrics[f"{prefix}/activity"] = band.activity_fraction.detach()
            metrics[f"{prefix}/floor_activation_fraction"] = band.floor_activation_fraction.detach()

    if output.dc_offset_output is not None:
        dc_output = output.dc_offset_output

        metrics["loss_g_dc_offset_local"] = dc_output.local.detach()
        metrics["loss_g_dc_offset_global"] = dc_output.global_mean.detach()

        for scale in dc_output.scales:
            prefix = (
                "loss_g_dc_offset_scale/"
                f"window_{scale.window_size}"
                f"_hop_{scale.hop_size}"
            )

            metrics[prefix] = scale.loss.detach()

    if output.cqt_consistency_output is not None:
        cqt_output = output.cqt_consistency_output

        metrics["loss_g_cqt_log_magnitude"] = cqt_output.log_magnitude.detach()
        metrics["cqt/prediction_log_magnitude_mean"] = cqt_output.prediction_log_magnitude_mean.detach()
        metrics["cqt/target_log_magnitude_mean"] = cqt_output.target_log_magnitude_mean.detach()

    rail_output = output.rail_occupancy_output

    if rail_output is not None:
        metrics["rail_occupancy/target_mean"] = rail_output.target_occupancy.detach()
        metrics["rail_occupancy/prediction_mean"] = rail_output.prediction_occupancy.detach()

        for scale in rail_output.scales:
            prefix = (
                "loss_g_rail_occupancy_scale_"
                f"window_{scale.window_size}"
                f"_hop_{scale.hop_size}"
            )

            metrics[f"{prefix}/loss"] = scale.loss.detach()
            metrics[f"{prefix}/target"] = scale.target_occupancy.detach()
            metrics[f"{prefix}/prediction"] = scale.prediction_occupancy.detach()
            metrics[f"{prefix}/target_peak"] = scale.target_peak_mean.detach()
            metrics[f"{prefix}/activity"] = scale.activity_fraction.detach()

    return metrics


def discriminator_loss_metrics(
    output: FamilyDiscriminatorLossOutput,
) -> dict[str, torch.Tensor]:
    metrics = {
        "loss_d_total": output.total.detach(),
        "loss_d_real": output.real.detach(),
        "loss_d_fake": output.fake.detach(),
    }

    for family, value in output.family_totals.items():
        metrics[f"loss_d_{family}_total"] = value.detach()

    for family, value in output.family_real.items():
        metrics[f"loss_d_{family}_real"] = value.detach()

    for family, value in output.family_fake.items():
        metrics[f"loss_d_{family}_fake"] = value.detach()

    return metrics


def generator_loss_contribution_metrics(
    output: VocoderGeneratorLossOutput,
    *,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    weighted_components = {
        "adversarial": output.adversarial.weighted.detach(),
        "feature_matching": output.feature_matching.weighted.detach(),
        "mrstft": output.mrstft.weighted.detach(),
        "waveform": output.waveform.weighted.detach(),
        "amplitude_excess": output.amplitude_excess.weighted.detach(),
        "temporal_gradient": output.temporal_gradient.weighted.detach(),
        "rms_envelope": output.rms_envelope.weighted.detach(),
        "band_power": output.band_power.weighted.detach(),
        "spectral_flatness": output.spectral_flatness.weighted.detach(),
        "dc_offset": output.dc_offset.weighted.detach(),
        "cqt_consistency": output.cqt_consistency.weighted.detach(),
        "rail_occupancy": output.rail_occupancy.weighted.detach(),
    }

    denominator = torch.stack(
        [
            value.detach().abs()
            for value in weighted_components.values()
        ]
    ).sum().clamp_min(eps)

    metrics: dict[str, torch.Tensor] = {}

    for name, value in weighted_components.items():
        contribution = value.abs() / denominator
        metrics[f"loss_g_contribution/{name}"] = contribution

    return metrics
