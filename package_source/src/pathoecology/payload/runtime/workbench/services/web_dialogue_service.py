import hashlib
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path

from workbench.services.session_runtime import guard_session_work

_SESSIONS = OrderedDict()
_LOCK = threading.RLock()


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
        import os

        audit_dir = path.parent / "vqa" / "web_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit = {
            k: result.get(k)
            for k in (
                "question",
                "answerability",
                "planning_attempts",
                "planning_errors",
                "anchoring",
                "coverage",
                "task_coverage",
                "requests",
            )
        }
        generation = result.get("answer_generation") or {}
        audit["generation"] = {
            k: generation.get(k) for k in ("status", "error", "validation_errors", "attempts")
        }
        from vqa import qwen_planner_backend

        audit["model_identity"] = {
            "loaded_model": qwen_planner_backend._LOADED_MODEL_NAME,
            "integrity_lock": qwen_planner_backend._LOADED_MODEL_LOCK,
        }
        target = audit_dir / (str(time.time_ns()) + ".json")
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384)
        with os.fdopen(fd, "w") as stream:
            json.dump(audit, stream, ensure_ascii=False, default=str)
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
        return result
