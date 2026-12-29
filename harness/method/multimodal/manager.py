"""Runs the configured modality providers."""

from __future__ import annotations


class MultimodalManager:
    def __init__(self, providers=()):
        self.providers = list(providers)
        ids = [getattr(provider, "provider_id", type(provider).__name__) for provider in self.providers]
        if len(ids) != len(set(ids)):
            raise ValueError("multimodal provider IDs must be unique")

    def start_due(self, step, graph) -> None:
        for provider in self.providers:
            provider.start_due(step, graph)

    def activate_due(self, step, graph, registry, train, val, decisions) -> list:
        proposals = []
        for provider in self.providers:
            proposals.extend(provider.activate_due(step, graph, registry, train, val, decisions))
        return proposals

    def prepare_delivery(self, graph, archive, sealed) -> None:
        for provider in self.providers:
            provider.prepare_delivery(graph, archive, sealed)

    def close(self) -> None:
        for provider in self.providers:
            close = getattr(provider, "close", None)
            if close is not None:
                close()

    def __bool__(self) -> bool:
        return bool(self.providers)


def build_multimodal_manager(cfg, splits, run_dir, model):
    """MultimodalManager with one provider per active config entry; None if there is none."""
    configured = cfg.multimodal.active
    if not configured:
        return None

    providers = []
    for provider_cfg in configured:
        if provider_cfg.backend == "prism2":
            from harness.method.multimodal.backends.prism2 import Prism2ServiceBackend
            from harness.method.multimodal.vision import VisionFeatureProvider
            backend = Prism2ServiceBackend(
                provider_cfg.service_url,
                provider_cfg.dataset_id,
                timeout_s=provider_cfg.request_timeout_s,
            )
            providers.append(VisionFeatureProvider(
                provider_cfg, cfg, splits, run_dir, model, backend,
            ))
        else:
            raise ValueError(f"unknown multimodal backend {provider_cfg.backend!r}")
    return MultimodalManager(providers)
