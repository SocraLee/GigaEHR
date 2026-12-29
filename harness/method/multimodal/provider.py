"""Base class of the modality providers."""

from __future__ import annotations

from harness.method.expert_io import _build_proposal
from harness.method.experts import expert_multimodal_integrate


class MultimodalFeatureProvider:
    """Audit records and graph-integration edits shared by the modality providers."""

    provider_id = "multimodal"
    modality = "unknown"

    def _record_expert(self, result, *, phase: str, step: int) -> None:
        for label, prompt, response in result.convo:
            self.expert_audits.append({
                "phase": phase,
                "step": step,
                "label": label,
                "model_name": self.model,
                "system_prompt": result.system_prompt,
                "prompt": prompt,
                "response": response,
                "narration": result.narration,
            })

    def _integration_proposals(self, step, graph, specs, train, decisions):
        result = expert_multimodal_integrate(
            graph=graph,
            specs=specs,
            train=train,
            decisions=decisions,
            model=self.model,
            seed=step,
        )
        self._record_expert(result, phase="graph-integration", step=step)
        self._save()
        prefix = getattr(self, "provider_id", "multimodal")
        proposals = []
        for index, item in enumerate(result.proposals):
            item.update({"id": f"{prefix}-{index}", "source": "multimodal", "built": None})
            proposal = _build_proposal(item, set(decisions))
            if proposal is not None:
                proposals.append(proposal)
        if not proposals:
            raise RuntimeError("multimodality expert did not produce a valid graph edit")
        return proposals

    def close(self) -> None:
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=False)
