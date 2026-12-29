from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from workbench.services.case_bundle_service import CaseBundleService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = Path(os.environ.get("PATHOECO_DATA_ROOT", "data")) / "private_case_graphs"
EXISTING_GRAPHS = PROJECT_ROOT / "task" / "private_case_graphs"
UPDATE_SCRIPT = Path(
    os.environ.get(
        "PATHOECO_CASE_GRAPH_WORKER", PROJECT_ROOT / "scripts" / "update_private_case_graph.py"
    )
)


def _extract_json(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    fallback: dict[str, Any] | None = None
    for i, char in enumerate(text):
        if char != "{":
            continue
        try:
            (value, _) = decoder.raw_decode(text[i:])
        except Exception:
            continue
        if not (isinstance(value, dict) and value.get("sample_id")):
            continue
        if "graph_path" in value and "recognized_claims" in value:
            return value
        fallback = value
    if fallback is None:
        raise RuntimeError("Could not parse JSON result from update_private_case_graph.py")
    return fallback


def _generated_answer_requires_fallback(text: str) -> bool:
    value = str(text or "").strip()
    if not value or "\N{REPLACEMENT CHARACTER}" in value:
        return True
    lowered = value.casefold()
    recommendation_phrases = (
        "recommend treatment",
        "recommend a drug",
        "should receive",
        "treatment strategy",
        "treatment need",
        "drug recommendation",
    )
    return any((phrase in lowered for phrase in recommendation_phrases))


def _render_bounded_graph_fallback(bundle: dict[str, Any]) -> str:
    private = dict(bundle.get("private_case_evidence", {}) or {})
    claims = list(private.get("claims", []) or [])
    bridges = list(private.get("marker_bridges", []) or [])
    parts = ["Private Case Graph evidence (user-supplied and not independently verified):"]
    status_by_entity: dict[str, set[str]] = {}
    for row in claims[:10]:
        entity = str(row.get("entity_label") or row.get("label") or "claim").strip()
        assay = str(row.get("assay") or "").strip()
        value = str(
            row.get("assay_value") or row.get("object_value") or row.get("predicate") or "reported"
        ).strip()
        status = str(row.get("normalized_status") or value).strip().casefold()
        source = str(row.get("source_id") or "source unavailable").strip()
        if entity and status:
            status_by_entity.setdefault(entity.casefold(), set()).add(status)
        assay_text = f" ({assay})" if assay else ""
        parts.append(f"- {entity}{assay_text}: {value}; source={source}.")
    conflicted = [entity for (entity, statuses) in status_by_entity.items() if len(statuses) > 1]
    if conflicted:
        parts.append(
            "Conflicting supplied observations are retained together for: "
            + ", ".join(conflicted)
            + "."
        )
    if bridges:
        examples = [
            f"{row.get('marker') or 'marker'} -> {row.get('mechanism_term') or 'mechanism term'}"
            for row in bridges[:6]
        ]
        parts.append("Marker-to-728 bridge examples: " + "; ".join(examples) + ".")
    parts.append(
        (
            "These bridge links do not convert mechanism activity into clinical biomarker status "
            "and do not establish treatment eligibility. No diagnosis, prescription, drug "
            "recommendation or dosing advice is provided."
        )
    )
    return "\n".join(parts)


class PrivateCaseEvidenceService:
    def graph_path(self, case_id: str) -> Path:
        if not case_id or Path(case_id).name != case_id:
            raise ValueError("Expected a case identifier.")
        name = f"{case_id}.json"
        current = GRAPH_DIR / name
        previous = EXISTING_GRAPHS / name
        return previous if previous.is_file() and not current.exists() else current

    def has_graph(self, case_id: str) -> bool:
        return self.graph_path(case_id).exists()

    def get_graph(self, case_id: str) -> dict[str, Any] | None:
        path = self.graph_path(case_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def add_evidence(
        self, *, case_id: str, text: str, source_id: str, evidence_type: str
    ) -> dict[str, Any]:
        if not UPDATE_SCRIPT.is_file():
            raise FileNotFoundError("The optional private case evidence worker is not configured.")
        directory = self.graph_path(case_id).parent
        directory.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        current = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            str(PROJECT_ROOT) if not current else str(PROJECT_ROOT) + os.pathsep + current
        )
        cmd = [
            sys.executable,
            str(UPDATE_SCRIPT),
            "--sample-id",
            case_id,
            "--text",
            text,
            "--source-id",
            source_id,
            "--evidence-type",
            evidence_type,
            "--graph-dir",
            str(directory),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError("Private case evidence update failed.\n" + proc.stderr[-6000:])
        result = _extract_json(proc.stdout)
        return result

    def case_graph_summary(self, case_id: str) -> dict[str, Any]:
        graph = self.get_graph(case_id)
        if not graph:
            return {"case_id": case_id, "claims": [], "markers": [], "marker_bridges": []}
        nodes = graph.get("nodes", {})
        edges = graph.get("edges", {})
        claims = []
        for node_id, node in nodes.items():
            if node.get("type") != "case_evidence_claim":
                continue
            attrs = dict(node.get("attrs", {}) or {})
            claims.append(
                {
                    "node_id": node_id,
                    "label": node.get("label"),
                    "kind": attrs.get("kind"),
                    "entity_label": attrs.get("entity_label"),
                    "predicate": attrs.get("predicate"),
                    "object_value": attrs.get("object_value"),
                    "assay": attrs.get("assay"),
                    "assay_value": attrs.get("assay_value"),
                    "temporality": attrs.get("temporality"),
                    "negated": attrs.get("negated", False),
                    "uncertain": attrs.get("uncertain", False),
                    "raw_span": attrs.get("raw_span"),
                    "alignment_status": attrs.get("alignment_status"),
                    "normalized_status": attrs.get("normalized_status"),
                    "evidence_type": attrs.get("evidence_type"),
                    "source_id": attrs.get("source_id"),
                }
            )
        markers = []
        for node_id, node in nodes.items():
            if node.get("type") != "clinical_marker":
                continue
            attrs = node.get("attrs", {}) or {}
            markers.append(
                {
                    "node_id": node_id,
                    "marker": node.get("label"),
                    "catalog_cancer": attrs.get("catalog_cancer"),
                    "category": attrs.get("category"),
                    "genes": attrs.get("genes", []),
                    "n_resolved_panel_terms": attrs.get("n_resolved_panel_terms"),
                    "bridge_completeness": attrs.get("bridge_completeness"),
                }
            )
        marker_bridges = []
        for edge in edges.values():
            if edge.get("predicate") != "bridges_to_728_term":
                continue
            source = nodes.get(edge.get("source"), {})
            target = nodes.get(edge.get("target"), {})
            marker_bridges.append(
                {"marker": source.get("label"), "mechanism_term": target.get("label")}
            )
        return {
            "case_id": case_id,
            "claims": claims,
            "markers": markers,
            "marker_bridges": marker_bridges[:80],
        }

    def build_qa_evidence_bundle(self, case_id: str) -> dict[str, Any]:
        base = CaseBundleService()
        return {
            "private_case_evidence": self.case_graph_summary(case_id),
            "txgame": base.get_txgame_preview(case_id, limit=8) or {},
            "pathoecology_evidence": base.get_evidence(case_id, limit=12) or [],
        }

    def answer_bounded(self, *, case_id: str, question: str) -> str | None:
        if not self.has_graph(case_id):
            return None
        bundle = self.build_qa_evidence_bundle(case_id)
        from reporting.llm_generate import call_llm_messages

        system_prompt = (
            "\nYou are the evidence-bounded dialogue layer of PathoEcology.\n\nAnswer ONLY from "
            "the supplied case evidence bundle.\n\nEvidence types must remain distinct:\n1. "
            "H&E/model-derived PathoEcology evidence.\n2. User-supplied or report-derived private "
            "case evidence.\n3. Public marker-to-mechanism knowledge links.\n4. Target and drug "
            "research evidence.\n\nRules:\n- Never turn histology-derived mechanism activity into "
            "a clinical biomarker status.\n- Never treat user-supplied evidence as independently "
            "verified unless the bundle explicitly states that.\n- Never invent a mutation, "
            "biomarker, mechanism, target, drug, indication or outcome.\n- Do not provide "
            "diagnosis, prescription, treatment recommendation or dosing.\n- Therapeutic items "
            "must be described as exploratory evidence or hypotheses.\n- If evidence is "
            "insufficient, explicitly say so.\n- If evidence conflicts, describe both sources and "
            "the conflict.\n- Distinguish direct marker evidence from mechanism-neighbor "
            "support.\n- Be concise and answer the user's actual question.\n"
        )
        user_prompt = (
            "QUESTION:\n"
            + question
            + "\n\nCASE EVIDENCE BUNDLE:\n"
            + json.dumps(bundle, ensure_ascii=False, indent=2, default=str)
        )
        answer = call_llm_messages(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_new_tokens=450,
            structured=False,
        )
        answer_text = str(answer or "").strip()
        if _generated_answer_requires_fallback(answer_text):
            return _render_bounded_graph_fallback(bundle)
        return answer_text or _render_bounded_graph_fallback(bundle)
