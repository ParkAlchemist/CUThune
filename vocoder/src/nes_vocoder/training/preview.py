from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import json

import numpy as np
import soundfile as sf
import torch
from matplotlib import pyplot as plt

from vocoder.src.nes_vocoder.eval.vocoder_diagnostics import create_diagnostic_figure, audio_to_cqt_norm, \
    audio_to_stft_db
from vocoder.src.nes_vocoder.training.supervision import (
    build_extended_supervision,
)


def tensor_to_audio_np(x: torch.Tensor) -> np.ndarray:
    x = x.detach().cpu().float()

    if x.ndim == 3:
        x = x[0, 0]
    elif x.ndim == 2:
        x = x[0]

    y = x.numpy()

    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.0:
        y = y / peak * 0.95

    return y.astype(np.float32)


def save_metadata(
    path: Path,
    payload: dict,
) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def crop_preview_spectral_features(
    features: np.ndarray,
    *,
    hop_length: int,
    start_sample: int,
    end_sample: int,
) -> np.ndarray:
    """
    Crop centered spectral features to the supervision region.

    Expected shape:
        [frequency_bins, frames]
    """
    start_frame = (start_sample + hop_length - 1) // hop_length
    end_frame = (end_sample + hop_length - 1) // hop_length

    if not (0 <= start_frame < end_frame <= features.shape[-1]):
        raise ValueError(
            "Invalid preview spectral crop: "
            f"[{start_frame}, {end_frame}) "
            f"for {features.shape[-1]} frames."
        )

    return features[..., start_frame:end_frame]


@torch.no_grad()
def export_preview_wavs(
    *,
    preview_dir: Path,
    generator: torch.nn.Module,
    preview_batches: Iterable[dict],
    device: torch.device,
    sample_rate: int,
    num_samples: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
    writer = None,
    global_step: int | None = None,
    hop_length: int,
    cqt_bins: int,
    bins_per_octave: int,
    fmin: float,
) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)

    was_training = generator.training
    generator.eval()

    try:
        written = 0
        for batch in preview_batches:
            cqt_extended = batch["cqt_extended"].to(
                device,
                non_blocking=True,
            )
            cqt = batch["cqt"].to(
                device,
                non_blocking=True,
            )
            rms_envelope = batch["rms_envelope_extended"].to(
                device,
                non_blocking=True,
            )
            rms_envelope_linear = batch["rms_envelope_linear_extended"].to(
                device,
                non_blocking=True,
            )
            real_audio = batch["audio"].to(
                device,
                non_blocking=True,
            )
            real_audio_extended = batch["audio_extended"].to(
                device,
                non_blocking=True,
            )
            supervision_start_sample = batch["supervision_start_sample"]
            supervision_end_sample = batch["supervision_end_sample"]
            context_frames = int(batch["generator_context_frames"][0])

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(
                    use_amp
                    and device.type == "cuda"
                ),
            ):
                fake_audio = generator(cqt_extended, rms_envelope, context_frames=context_frames)

            supervision = build_extended_supervision(
                prediction=fake_audio,
                target=real_audio,
                extended_target=real_audio_extended,
                start_sample=supervision_start_sample,
                end_sample=supervision_end_sample,
            )

            batch_size = int(cqt_extended.shape[0])
            source_paths = batch.get(
                "source_path",
                [""] * batch_size,
            )

            for item_index in range(batch_size):
                if written >= num_samples:
                    return

                real_np = tensor_to_audio_np(
                    real_audio[item_index:item_index + 1]
                )
                fake_np = tensor_to_audio_np(
                    fake_audio[item_index:item_index + 1]
                )

                real_extended_np = supervision.target[item_index, 0].detach().cpu().float().numpy()
                fake_extended_np = supervision.prediction[item_index, 0].detach().cpu().float().numpy()
                start_sample = supervision.start_sample
                end_sample = supervision.end_sample

                prefix = f"sample_{written:04d}"

                sf.write(
                    preview_dir / f"{prefix}_real.wav",
                    real_np,
                    sample_rate,
                )
                sf.write(
                    preview_dir / f"{prefix}_fake.wav",
                    fake_np,
                    sample_rate,
                )

                save_metadata(
                    preview_dir / f"{prefix}_metadata.json",
                    {
                        "sample_index": written,
                        "source_path": source_paths[item_index],
                        "frame_start": int(
                            batch["frame_start"][item_index]
                        ),
                        "frame_end": int(
                            batch["frame_end"][item_index]
                        ),
                        "sample_start": int(
                            batch["sample_start"][item_index]
                        ),
                        "sample_end": int(
                            batch["sample_end"][item_index]
                        ),
                        "sampling_mode": batch["sampling_mode"][item_index],
                        "sampling_requested_mode": batch["sampling_requested_mode"][item_index],
                        "sampling_fallback": float(
                            batch["sampling_fallback"][item_index]
                        ),
                        "silence_fraction": float(
                            batch["silence_fraction"][item_index]
                        ),
                        "rms_linear_mean": float(
                            rms_envelope_linear[item_index].float().mean()
                        ),
                        "rms_conditioning_min": float(
                            rms_envelope[item_index].detach().float().min().cpu()
                        ),
                        "rms_conditioning_max": float(
                            rms_envelope[item_index].detach().float().max().cpu()
                        ),
                        "loss_context_enabled": start_sample > 0,
                        "supervision_start_sample": start_sample,
                        "supervision_end_sample": end_sample,
                        "extended_samples": int(fake_extended_np.shape[-1]),
                        "context_left_valid_samples": int(
                            batch["context_left_valid_samples"][item_index]
                        ),
                        "context_right_valid_samples": int(
                            batch["context_right_valid_samples"][item_index]
                        ),
                    },
                )

                real_cqt_extended = audio_to_cqt_norm(
                    y=real_extended_np,
                    sample_rate=sample_rate,
                    hop_length=hop_length,
                    n_bins=cqt_bins,
                    bins_per_octave=bins_per_octave,
                    fmin_hz=fmin,
                )

                fake_cqt_extended = audio_to_cqt_norm(
                    y=fake_extended_np,
                    sample_rate=sample_rate,
                    hop_length=hop_length,
                    n_bins=cqt_bins,
                    bins_per_octave=bins_per_octave,
                    fmin_hz=fmin,
                )

                real_cqt_center = crop_preview_spectral_features(
                    real_cqt_extended,
                    hop_length=hop_length,
                    start_sample=start_sample,
                    end_sample=end_sample,
                )

                fake_cqt_center = crop_preview_spectral_features(
                    fake_cqt_extended,
                    hop_length=hop_length,
                    start_sample=start_sample,
                    end_sample=end_sample,
                )

                real_stft_extended = audio_to_stft_db(
                    y=real_extended_np,
                    sample_rate=sample_rate,
                    n_fft=1024,
                    hop_length=hop_length,
                )

                fake_stft_extended = audio_to_stft_db(
                    y=fake_extended_np,
                    sample_rate=sample_rate,
                    n_fft=1024,
                    hop_length=hop_length,
                )

                real_stft_center = crop_preview_spectral_features(
                    real_stft_extended,
                    hop_length=hop_length,
                    start_sample=start_sample,
                    end_sample=end_sample,
                )

                fake_stft_center = crop_preview_spectral_features(
                    fake_stft_extended,
                    hop_length=hop_length,
                    start_sample=start_sample,
                    end_sample=end_sample,
                )

                figure = create_diagnostic_figure(
                    conditioning_cqt=cqt[item_index].detach().float().cpu().numpy(),
                    real_cqt=real_cqt_center,
                    fake_cqt=fake_cqt_center,
                    real_stft=real_stft_center,
                    fake_stft=fake_stft_center,
                    real_audio=real_np,
                    fake_audio=fake_np,
                    sample_rate=sample_rate,
                    title=f"Vocoder preview sample {written:04d}",
                )

                if writer is not None and global_step is not None:
                    tag = f"preview/sample_{written:04d}"

                    writer.add_figure(
                        f"{tag}/diagnostics",
                        figure,
                        global_step = global_step,
                        close = True,
                    )

                    writer.add_audio(
                        f"{tag}/real",
                        torch.from_numpy(
                            real_np
                        ).unsqueeze(0),
                        global_step = global_step,
                        sample_rate = sample_rate,
                    )

                    writer.add_audio(
                        f"{tag}/fake",
                        torch.from_numpy(
                            fake_np
                        ).unsqueeze(0),
                        global_step = global_step,
                        sample_rate = sample_rate,
                    )

                    spliced_audio = fake_extended_np.copy()

                    # Only normalize the exported copy if needed.
                    peak = float(np.max(np.abs(spliced_audio)))

                    if peak > 1.0:
                        spliced_audio = spliced_audio / peak * 0.95

                    sf.write(
                        preview_dir / f"{prefix}_spliced.wav",
                        spliced_audio.astype(np.float32),
                        sample_rate,
                    )

                    writer.add_audio(
                        f"{tag}/spliced",
                        torch.from_numpy(
                            spliced_audio.astype(np.float32)
                        ).unsqueeze(0),
                        global_step=global_step,
                        sample_rate=sample_rate,
                    )
                else:
                    plt.close(figure) \


                written += 1

    finally:
        generator.train(was_training)

