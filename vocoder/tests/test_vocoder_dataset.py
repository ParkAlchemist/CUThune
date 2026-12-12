import torch

from vocoder.src.nes_vocoder.data.utils import extract_extended_waveform


def test_extended_waveform_interior():
    waveform = torch.arange(
        100,
        dtype=torch.float32,
    )

    result = extract_extended_waveform(
        waveform,
        start_sample=30,
        segment_samples=20,
        context_samples=10,
    )

    assert result.audio.shape == (
        1,
        40,
    )

    assert result.supervision_start_sample == 10
    assert result.supervision_end_sample == 30

    torch.testing.assert_close(
        result.audio[0],
        waveform[20:60],
    )

    torch.testing.assert_close(
        result.audio[0, 10:30],
        waveform[30:50],
    )

    assert result.left_valid_samples == 10
    assert result.right_valid_samples == 10


def test_extended_waveform_start_boundary():
    waveform = torch.arange(
        100,
        dtype=torch.float32,
    )

    result = extract_extended_waveform(
        waveform,
        start_sample=0,
        segment_samples=20,
        context_samples=10,
    )

    torch.testing.assert_close(
        result.audio[0, :10],
        torch.zeros(10),
    )

    torch.testing.assert_close(
        result.audio[0, 10:30],
        waveform[:20],
    )

    assert result.left_valid_samples == 0
    assert result.right_valid_samples == 10


def test_extended_waveform_end_boundary():
    waveform = torch.arange(
        100,
        dtype=torch.float32,
    )

    result = extract_extended_waveform(
        waveform,
        start_sample=90,
        segment_samples=20,
        context_samples=10,
    )

    torch.testing.assert_close(
        result.audio[0, 10:20],
        waveform[90:100],
    )

    torch.testing.assert_close(
        result.audio[0, 20:],
        torch.zeros(20),
    )

    assert result.left_valid_samples == 10
    assert result.right_valid_samples == 0


def test_extended_waveform_zero_context():
    waveform = torch.arange(
        100,
        dtype=torch.float32,
    )

    result = extract_extended_waveform(
        waveform,
        start_sample=30,
        segment_samples=20,
        context_samples=0,
    )

    torch.testing.assert_close(
        result.audio[0],
        waveform[30:50],
    )

    assert result.supervision_start_sample == 0
    assert result.supervision_end_sample == 20


