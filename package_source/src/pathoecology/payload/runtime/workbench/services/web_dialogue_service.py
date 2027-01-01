import hashlib
import json
import os
import tempfile
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from workbench.services.session_runtime import guard_session_work

_SESSIONS = OrderedDict()
_LOCK = threading.RLock()


class DialogueAudit:
    """Keep each conversation under its case, with one directory per submitted question."""

    def __init__(self, root):
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
        self.directory = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
        self.turn = 0

    def save(self, question, result):
        from vqa import qwen_planner_backend

        generation = result.get("answer_generation") or {}
        sources = result.get("answer_sources") or generation.get("source_ledger") or {}
        paragraphs = generation.get("paragraphs") or []
        response = {
            "question": question,
            "answer": result["answer"],
            "source_links": result.get("source_links", []),
            "regions": result.get("region_grounding", []),
        }
        evidence = {"paragraphs": paragraphs, "sources": sources}
        if not sources:
            evidence["claims"] = result.get("claims", [])
        checks = {
            "answerability": result.get("answerability"),
            "generation": {
                k: generation[k]
                for k in (
                    "status",
                    "review_status",
                    "error",
                    "validation_errors",
                    "support_audit",
                    "set_verifications",
                    "obligation_checks",
                    "tissue_coverage",
                    "drug_task_coverage",
                    "answer_quality",
                )
                if k in generation
            },
            "planning_errors": result.get("planning_errors", []),
            "coverage": result.get("coverage"),
            "request_checks": [
                {
                    "request_id": item.get("request_id"),
                    "operation": (item.get("contract") or {}).get("operation"),
                    "coverage": item.get("coverage"),
                }
                for item in result.get("query_results") or []
            ],
            "task_coverage": result.get("task_coverage"),
            "final_question_coverage": result.get("final_question_coverage"),
            "guardrail": result.get("guardrail"),
        }
        trace = {
            "model": qwen_planner_backend._LOADED_MODEL_NAME,
            "integrity_lock": qwen_planner_backend._LOADED_MODEL_LOCK,
            "requests": result.get("requests", []),
            "anchoring": result.get("anchoring"),
            "planning_attempts": result.get("planning_attempts", []),
            "generation_attempts": generation.get("attempts", []),
        }
        files = {"answer": response, "evidence": evidence, "checks": checks, "trace": trace}
        with tempfile.TemporaryDirectory(dir=self.directory) as staging:
            for name, data in files.items():
                path = Path(staging) / (name + ".json")
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(data, stream, ensure_ascii=False, default=str, indent=2)
                    stream.write("\n")
            Path(staging).rename(self.directory / f"turn_{self.turn + 1:04d}")
        self.turn += 1


def displayed_report_context(report, bundle):
    terms = sorted(
        report.get("mechanism", {}).get("formal_terms", []),
        key=lambda t: (-float(t["score"]), t["term_id"]),
    )[:3]
    (bindings, lines) = ({}, [])
    for index, term in enumerate(terms, 1):
        name = term.get("term_name") or term["term_id"]
        bindings[f"M{index}"] = dict(type="term", label=name, canonical=name)
        lines.append(f"Pathway: {name} ({term['term_id']}). Model score {term['score']:.8g}.")
    pcep = report.get("mechanism", {}).get("pcep_state", {})
    scores = pcep.get("pcep_scores") or pcep.get("stable_pcep_z") or {}
    if scores:
        name = min(scores, key=lambda n: (-abs(scores[n]), n))
        bindings["P_HINT"] = dict(type="pcep", label=name, canonical=name)
        lines.append(f"PCEP coordinate: {name} = {scores[name]:.8g}")
    targets = report.get("therapeutics", {}).get("formal_target_hypotheses", [])
    if targets:
        bindings["T1"] = dict(
            type="target", label=targets[0]["target"], canonical=targets[0]["target"]
        )
    text = "\n".join(lines)
    return dict(
        report_context_id="web-" + hashlib.sha256(text.encode()).hexdigest()[:20],
        case_id=report.get("case_id") or report["sample_id"],
        text=text,
        bindings=bindings,
        selection_rules={
            "mechanisms": "top three stored slide pathway scores, then term_id; same web display",
            "pcep": "largest absolute stored PCA coordinate",
            "target": "first existing target display rank",
        },
        _source_path=bundle.get("report_uri"),
    )


@guard_session_work
def answer_web_dialogue(bundle_path, question, *, session_id=None, **selection):
    from vqa.service import DialogueSession

    path = Path(bundle_path).resolve()
    bundle = json.loads(path.read_text())
    tracked = [path, Path(bundle["txgame_uri"]), Path(bundle["pcep_state_uri"])]
    stamp = tuple(((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in tracked))
    key = (session_id, stamp)
    with _LOCK:
        now = time.monotonic()
        for old in [k for (k, (_, tick)) in _SESSIONS.items() if now - tick > 3600]:
            del _SESSIONS[old]
        if session_id and key in _SESSIONS:
            (session, _) = _SESSIONS.pop(key)
        else:
            session = DialogueSession(path)
            session.audit = DialogueAudit(path.parent / "vqa" / "web_audit")
            session.loaded_case[1]["_query_report_context"] = displayed_report_context(
                session.loaded_case[1], bundle
            )
        if session_id:
            _SESSIONS[key] = (session, now)
            while len(_SESSIONS) > 32:
                _SESSIONS.popitem(last=False)
        from vqa.spatial.spatial_queries import WEB_ARTIFACT_ROOT

        artifact_token = WEB_ARTIFACT_ROOT.set(path.parent / "vqa" / "spatial_artifacts")
        try:
            result = session.ask(question, **selection)
        finally:
            WEB_ARTIFACT_ROOT.reset(artifact_token)
        from workbench.services.answer_presentation import (
            collect_regions,
            public_answer,
            public_source_links,
        )

        result["region_grounding"] = collect_regions(result)
        from vqa.evidence.term_names import display_term_names

        result["answer"] = display_term_names(public_answer(question, result))
        result["source_links"] = public_source_links(result)
        result["web_dispatch"] = dict(
            service="vqa.service.DialogueSession",
            router="semantic_dialogue",
            stateful=bool(session_id),
            turn=session.state.turn,
        )
        session.audit.save(question, result)
        return result
