import torch

from vocoder.src.nes_vocoder.training.metrics import VectorMetricAccumulator, route_metrics, assert_disjoint_metric_keys


def test_vector_accumulator():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    accumulator = VectorMetricAccumulator(
        device=device,
    )

    accumulator.update({
        "loss_g_total": torch.tensor(
            2.0,
            device=device,
        ),
        "loss_d_total": torch.tensor(
            3.0,
            device=device,
        ),
    })

    accumulator.update({
        "loss_g_total": torch.tensor(
            4.0,
            device=device,
        ),
    })

    means, maxima, count = (
        accumulator.flush()
    )

    assert means["loss_g_total"] == 3.0
    assert maxima["loss_g_total"] == 4.0

    assert means["loss_d_total"] == 3.0
    assert count == 2


def test_metric_routing():
    metrics = {
        "loss_g_total": torch.tensor(2.0),
        "decoder_film/layer_0/modulation_ratio":
            torch.tensor(0.1),
        "sampling/fallback_fraction": 0.2,
    }

    vector, sparse, cpu = route_metrics(
        metrics
    )

    assert "loss_g_total" in vector
    assert (
        "decoder_film/layer_0/modulation_ratio"
        in sparse
    )
    assert "sampling/fallback_fraction" in cpu


def test_accumulator_key_disjointness():
    core_means = {
        "loss_g_total": 2.0,
    }

    sparse_means = {
        "decoder_film/layer_0/modulation_ratio": 0.12,
    }

    sparse_maxima = {
        "decoder_film/layer_0/modulation_ratio": 0.18,
    }

    cpu_means = {
        "sampling/fallback_fraction": 0.1,
    }

    # Correct: different accumulator ownership.
    assert_disjoint_metric_keys(
        core_means,
        sparse_means,
        cpu_means,
    )

    # Incorrect: means and maxima from the same accumulator.
    try:
        assert_disjoint_metric_keys(
            sparse_means,
            sparse_maxima,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError(
            "Expected duplicate metric keys."
        )


