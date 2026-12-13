from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

from shared.src.chiptune_shared.nn.blocks.channel_attention import ECABlock1d
from shared.src.chiptune_shared.nn.blocks.convnext import ConvNeXtContextTrunk1d
from shared.src.chiptune_shared.nn.blocks.featurewise_linear_modulation import BoundedTemporalFiLM1d, BoundedFiLMOutput
from vocoder.src.nes_vocoder.config.schema import (
    VocoderGeneratorModelConfig,
)
from vocoder.src.nes_vocoder.models.blocks.cqt_encoder import CQTEncoder

from vocoder.src.nes_vocoder.models.blocks.residual import get_activation, remove_parametrized_weight_norm, ResBlock1D
from vocoder.src.nes_vocoder.models.blocks.rms_embedding import RMSEnvelopeEmbeddingOutput, RMSEnvelopeEmbedding


@dataclass(frozen=True)
class GeneratorForwardOutput:
    audio: torch.Tensor
    pre_tanh: torch.Tensor
    rms_embedding: RMSEnvelopeEmbeddingOutput | None = None
    decoder_film: list[BoundedFiLMOutput | None] | None = None


class EncoderFeatureFusion(nn.Module):
    def __init__(
            self,
            cqt_channels: int,
            rms_channels: int,
            out_channels: int,
    ) -> None:
        super().__init__()

        self.cqt_norm = nn.GroupNorm(num_groups=1, num_channels=cqt_channels, eps=1e-5)
        self.rms_norm = nn.GroupNorm(num_groups=1, num_channels=rms_channels, eps=1e-4)

        self.fusion_proj = nn.Conv1d(
            in_channels=cqt_channels + rms_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=True,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(
            self.fusion_proj.weight,
            mode="fan_in",
            nonlinearity="linear",
        )
        nn.init.zeros_(self.fusion_proj.bias)

    def forward(
            self,
            cqt_embedding: torch.Tensor,
            rms_embedding: torch.Tensor,
    ) -> torch.Tensor:
        cqt_normed = self.cqt_norm(cqt_embedding)
        rms_normed = self.rms_norm(rms_embedding)

        fused = torch.cat([cqt_normed, rms_normed], dim=1)
        return self.fusion_proj(fused)


def crop_temporal_context(
    value: torch.Tensor,
    *,
    context_frames: int,
) -> torch.Tensor:
    if context_frames < 0:
        raise ValueError(
            "context_frames must be non-negative."
        )

    if context_frames == 0:
        return value

    if value.shape[-1] <= 2 * context_frames:
        raise ValueError(
            "Sequence too short for context crop: "
            f"length={value.shape[-1]}, "
            f"context={context_frames}."
        )

    return value[..., context_frames:-context_frames]


class CQTUHiFiGANGenerator(nn.Module):
    """
    Lightweight CQT-conditioned HiFi-GAN-style generator.

    Input:
        [B, Bins, T]
        or [B, 1, Bins, T]

    Output:
        [B, 1, T * Hop]
    """

    def __init__(
            self,
            cqt_bins: int,
            bins_per_octave: int,
            model_config: VocoderGeneratorModelConfig,
    ) -> None:
        super().__init__()
        self.config = model_config

        if len(model_config.upsample_rates) != len(model_config.upsample_kernel_sizes):
            raise ValueError("upsample_rates and upsample_kernel_sizes must match.")

        if len(model_config.resblock_kernel_sizes) != len(model_config.resblock_dilation_sizes):
            raise ValueError(
                "resblock_kernel_sizes and resblock_dilation_sizes must match."
            )

        if model_config.encoder.enabled:
            self.encoder = CQTEncoder(
                n_bins=cqt_bins,
                bins_per_octave=bins_per_octave,
                out_channels=model_config.upsample_initial_channel,
                initial_channels=model_config.encoder.initial_channel,
                max_channels=model_config.encoder.max_channels,
                target_frequency_octaves=model_config.encoder.target_frequency_octaves,
                output_frequency_slots=model_config.encoder.output_frequency_slots,
                maximum_stages=model_config.encoder.maximum_stages,
                channel_multiplier=model_config.encoder.channel_multiplier,
                frequency_kernel_octaves=model_config.encoder.frequency_kernel_octaves,
                maximum_frequency_kernel=model_config.encoder.maximum_frequency_kernel,
                maximum_kernel_input_fraction=model_config.encoder.maximum_kernel_input_fraction,
                minimum_frequency_kernel=model_config.encoder.minimum_frequency_kernel,
                temporal_kernel_size=model_config.encoder.temporal_kernel_size,
                output_temporal_kernel_size=model_config.encoder.output_temporal_kernel_size,
                normalization=model_config.encoder.normalization,
                cqt_floor_value=-1.0,
            )
        else:
            self.encoder = weight_norm(
                nn.Conv1d(
                    cqt_bins,
                    model_config.upsample_initial_channel,
                    kernel_size=7,
                    stride=1,
                    padding=0,
                )
            )

        self.rms_embedding = RMSEnvelopeEmbedding(
            hidden_channels=model_config.rms_embedding.hidden_channels,
            kernel_size=model_config.rms_embedding.kernel_size,
            layer_scale_initial=model_config.rms_embedding.layer_scale_initial,
            remap_to_activity=model_config.rms_embedding.remap_to_activity,
        )

        self.feature_fusion = EncoderFeatureFusion(
            cqt_channels=model_config.upsample_initial_channel,
            rms_channels=model_config.rms_embedding.hidden_channels,
            out_channels=model_config.upsample_initial_channel,
        ) if model_config.rms_embedding.stem_embedding else None

        context_config = model_config.context

        if context_config.enabled:
            self.context_trunk = ConvNeXtContextTrunk1d(
                channels=model_config.upsample_initial_channel,
                number_of_blocks=context_config.number_of_blocks,
                block_type=context_config.block_type,
                kernel_size=context_config.kernel_size,
                dilation = context_config.dilation,
                multi_kernel_sizes=(
                    context_config.multi_kernel_sizes
                ),
                multi_kernel_dilations = (
                    context_config.multi_kernel_dilations
                ),
                expansion_ratio = context_config.expansion_ratio,
                layer_scale_initial = (
                    context_config.layer_scale_initial
                ),
                attn_config=context_config.attention,
                use_grn=context_config.use_grn,
                grn_eps=context_config.grn_eps,
            )
        else:
            self.context_trunk = nn.Identity()

        self.ups = nn.ModuleList()
        self.mrf_ecas = nn.ModuleList()
        self.films = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        current_channels = model_config.upsample_initial_channel

        for upsample_rate, upsample_kernel_size in zip(
            model_config.upsample_rates,
            model_config.upsample_kernel_sizes,
        ):
            next_channels = current_channels // 2

            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        current_channels,
                        next_channels,
                        kernel_size=upsample_kernel_size,
                        stride=upsample_rate,
                        padding=(upsample_kernel_size - upsample_rate) // 2,
                    )
                )
            )

            for kernel_size, dilations in zip(
                model_config.resblock_kernel_sizes,
                model_config.resblock_dilation_sizes,
            ):
                self.resblocks.append(
                    ResBlock1D(
                        channels=next_channels,
                        kernel_size=kernel_size,
                        dilations=dilations,
                        activation=model_config.activation,
                        snake_beta_config=model_config.snake_beta,
                        alias_free_config=model_config.alias_free,
                    )
                )

            if model_config.eca.enabled:
                self.mrf_ecas.append(
                    ECABlock1d(
                        channels=next_channels,
                        kernel_size=model_config.eca.kernel_size,
                        gamma=model_config.eca.gamma,
                        beta=model_config.eca.beta,
                        minimum_kernel_size=model_config.eca.minimum_kernel_size,
                        residual=model_config.eca.residual,
                    )
                )
            else:
                self.mrf_ecas.append(nn.Identity())



            current_channels = next_channels

        for enabled, feature_channel, hidden_channel, kernel_size, scale_bound, shift_bound in zip(
            self.config.decoder_film.flags,
            self.config.decoder_film.feature_channels,
            self.config.decoder_film.hidden_channels,
            self.config.decoder_film.kernel_sizes,
            self.config.decoder_film.scale_bounds,
            self.config.decoder_film.shift_bounds,
        ):
            if enabled:
                self.films.append(
                    BoundedTemporalFiLM1d(
                        condition_channels=self.config.rms_embedding.hidden_channels,
                        feature_channels=feature_channel,
                        hidden_channels=hidden_channel,
                        kernel_size=kernel_size,
                        scale_bound=scale_bound,
                        shift_bound=shift_bound,
                    )
                )
            else:
                self.films.append(nn.Identity())

        self.activation_post = get_activation(model_config.activation, current_channels, model_config.snake_beta, model_config.alias_free)

        self.conv_post = weight_norm(
            nn.Conv1d(
                current_channels,
                1,
                kernel_size=7,
                stride=1,
                padding=3,
            )
        )

        self.reset_parameters()

    @property
    def total_upsample_factor(self) -> int:
        factor = 1
        for rate in self.config.upsample_rates:
            factor *= rate
        return factor

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
            self,
            cqt: torch.Tensor,
            rms_envelope: torch.Tensor,
            *,
            context_frames: int = 0,
            return_diagnostics: bool = False,
    ) -> torch.Tensor | GeneratorForwardOutput:
        if cqt.ndim == 4:
            # [B, 1, F, T] -> [B, F, T]
            cqt = cqt[:, 0, :, :]

        if cqt.ndim != 3:
            raise ValueError(
                f"Expected CQT shape [B,F,T] or [B,1,F,T], got {tuple(cqt.shape)}"
            )

        if rms_envelope.ndim != 3 or rms_envelope.shape[1] != 1:
            raise ValueError(
                f"Expected RMS envelope [B, 1, T] "
                f"got {tuple(rms_envelope.shape)} instead"
            )

        if cqt.shape[0] != rms_envelope.shape[0]:
            raise ValueError(
                f"CQT and RMS batch sizes differ: "
                f"{cqt.shape[0]} != {rms_envelope.shape[0]}"
            )

        if cqt.shape[-1] != rms_envelope.shape[-1]:
            raise ValueError(
                f"CQT and RMS frame counts differ: "
                f"{cqt.shape[-1]} != {rms_envelope.shape[-1]}"
            )

        if not self.config.encoder.enabled:
            cqt = F.pad(cqt, (3, 3), mode="constant", value=-1.0)
        cqt_features = self.encoder(cqt)

        rms_diagnostics = None
        film_diagnostics = []

        rms_features, rms_activity = self.rms_embedding(rms_envelope)

        if self.config.rms_embedding.stem_embedding:
            x = self.feature_fusion(cqt_features, rms_features)

            if return_diagnostics:
                rms_features_center = crop_temporal_context(
                    rms_features,
                    context_frames=context_frames,
                )
                cqt_features_center = crop_temporal_context(
                    cqt_features,
                    context_frames=context_frames,
                )
                rms_activity_center = crop_temporal_context(
                    rms_activity,
                    context_frames=context_frames,
                )
                rms_diagnostics = self._rms_diagnostics(
                    activity=rms_activity_center,
                    rms_features=rms_features_center,
                    cqt_features=cqt_features_center,
                )
        else:
            x = cqt_features

        x = self.context_trunk(x)

        x = crop_temporal_context(
            x,
            context_frames=context_frames,
        )

        rms_features = crop_temporal_context(
            rms_features,
            context_frames=context_frames,
        )

        rms_activity = crop_temporal_context(
            rms_activity,
            context_frames=context_frames,
        )

        num_resblocks_per_stage = len(self.config.resblock_kernel_sizes)
        resblock_index = 0

        for up, eca, film in zip(self.ups, self.mrf_ecas, self.films):
            x = F.leaky_relu(x, negative_slope=0.1)
            x = up(x)

            fused = None

            for _ in range(num_resblocks_per_stage):
                rb_out = self.resblocks[resblock_index](x)
                fused = rb_out if fused is None else fused + rb_out
                resblock_index += 1

            x = fused / num_resblocks_per_stage

            x = eca(x)

            diag = film(
                features=x,
                condition=rms_features,
                activity=rms_activity,
                return_diagnostics=return_diagnostics,
            ) if isinstance(film, BoundedTemporalFiLM1d) else x

            if return_diagnostics and isinstance(diag, BoundedFiLMOutput):
                film_diagnostics.append(diag)
                x = diag.output
            else:
                x = diag

        x = self.activation_post(x)
        pre_tanh = self.conv_post(x).float()

        audio = torch.tanh(pre_tanh) if self.config.final_tanh else pre_tanh

        if return_diagnostics:
            return GeneratorForwardOutput(
                audio=audio,
                pre_tanh=pre_tanh,
                rms_embedding=rms_diagnostics,
                decoder_film=film_diagnostics,
            )

        return audio

    def _rms_diagnostics(
            self,
            *,
            activity: torch.Tensor,
            rms_features: torch.Tensor,
            cqt_features: torch.Tensor,
    ) -> RMSEnvelopeEmbeddingOutput:
        if self.rms_embedding is None:
            raise RuntimeError(
                "RMS diagnostics requested while "
                "RMS conditioning is disabled."
            )

        activity_detached = activity.detach().float()
        rms_detached = rms_features.detach().float()
        cqt_detached = cqt_features.detach().float()

        return RMSEnvelopeEmbeddingOutput(
            activity_mean=activity_detached.mean(),
            silence_fraction=(activity_detached <= 0.369).float().mean(),
            embedding_mean=rms_detached.mean(),
            embedding_rms=torch.sqrt(rms_detached.square().mean() + 1e-8),
            embedding_max_abs=rms_detached.abs().amax(),
            to_cqt_ratio=rms_detached.norm() / cqt_detached.norm().clamp_min(1e-8),
        )

    def remove_weight_norm(self) -> None:
        remove_parametrized_weight_norm(self.encoder)

        for up in self.ups:
            remove_parametrized_weight_norm(up)

        for block in self.resblocks:
            block.remove_weight_norm()

        remove_parametrized_weight_norm(self.conv_post)
