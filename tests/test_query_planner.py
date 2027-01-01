import sys
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "package_source/src/pathoecology/payload/runtime")
)
from vqa.evidence.atlas_runtime import register_subjects
from vqa.planning.conversation import ConversationState
from vqa.planning.request_contract import make_packet, selected_entities, validate_contract
from vqa.planning.typed_contract_calls import decode_calls, planner_schema


def references(count, kind="term"):
    return {f"D{i}": dict(type=kind, canonical=f"Item {i}") for i in range(count)}


def summary(exclude=""):
    return dict(
        operation="report_summary",
        report_ref="R0",
        exclude_ref=exclude,
        detail="observations_and_limits",
    )


def validator(packet):
    schema = planner_schema(packet)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


class ReferenceTypes(unittest.TestCase):
    def test_panel_sizes(self):
        for n in (0, 1, 14, 15, 16, 17, 728):
            with self.subTest(count=n):
                table = dict(references(n), R0=dict(type="report", canonical="report"))
                schema = validator(dict(references=table))
                schema.validate(dict(requests=[summary()]))
                for value in ("R0", "registered_matching_records", f"D{n}"):
                    self.assertFalse(schema.is_valid(dict(requests=[summary(value)])))
                if n:
                    schema.validate(dict(requests=[summary(f"D{n - 1}")]))

    def test_optional_concept(self):
        for n in (1, 15, 16, 17, 128):
            with self.subTest(count=n):
                table = dict(references(n, "method_concept"), R1=dict(type="term", canonical="A"))
                schema = validator(dict(references=table))
                call = dict(operation="method_definition", concept_ref="D0", other_ref="")
                schema.validate(dict(requests=[call]))
                self.assertFalse(schema.is_valid(dict(requests=[dict(call, other_ref="R1")])))

    def test_disjoint_reference_types(self):
        table = references(728)
        for kind in ("endpoint", "sec", "target", "drug", "pcep"):
            for i in range(32):
                key = f"{kind}{i}"
                table[key] = dict(type=kind, canonical=key)
        schema = validator(dict(references=table))
        for op, field, good, args in [
            ("cohort_association", "endpoint_ref", "endpoint0", dict(sec_ref="sec1")),
            ("target_ranking", "subject_ref", "target0", {}),
            ("official_drug_label", "drug_ref", "drug0", dict(question="approval_conditions")),
            (
                "spatial_sets",
                "right_ref",
                "D727",
                dict(left_ref="D0", format="complete_comparison"),
            ),
        ]:
            with self.subTest(operation=op):
                call = dict(operation=op, **args)
                for value in (
                    "endpoint0",
                    "target0",
                    "drug0",
                    "D727",
                    "pcep1",
                    "R0",
                    "",
                    "registered_matching_records",
                ):
                    call[field] = value
                    valid = value == good or (
                        op == "cohort_association" and value == "registered_matching_records"
                    )
                    self.assertEqual(schema.is_valid(dict(requests=[call])), valid, value)

    def test_no_references(self):
        schema = validator(dict(references={}))
        schema.validate(dict(requests=[dict(clarify="ambiguous_request")]))
        self.assertFalse(schema.is_valid(dict(requests=[summary()])))
        self.assertFalse(
            schema.is_valid(dict(requests=[dict(operation="treatment_context", subject_ref="R0")]))
        )


class ReportSelection(unittest.TestCase):
    def packet(self, question):
        names = ["Glucose homeostasis", "Iron transport", "DNA repair"]
        names.extend(f"Example pathway {i}" for i in range(725))
        rows = [dict(term_name=name, term_id=f"GO:{i:07d}") for i, name in enumerate(names)]
        context = dict(
            case_id="case",
            report_context_id="report",
            text="\n".join(f"Pathway: {row['term_name']} ({row['term_id']})" for row in rows[:5]),
        )
        report = dict(_query_report_context=context, mechanism=dict(formal_terms=rows))
        packet = make_packet(question, report, ConversationState(case_id="case"))
        self.assertEqual(packet["errors"], [])
        register_subjects(packet)
        return packet

    def test_report_selection(self):
        for question, exclusion, expected in [
            ("Summarize the report.", "", [1, 2, 3, 4, 5]),
            (
                "Summarize the initial report on this slide and its main pathways.",
                "",
                [1, 2, 3, 4, 5],
            ),
            ("Summarize the report without excluding DNA repair.", "", [1, 2, 3, 4, 5]),
            ("Do not exclude Iron transport from the report.", "", [1, 2, 3, 4, 5]),
            ("Summarize the report. Does this exclude DNA repair?", "", [1, 2, 3, 4, 5]),
            ("Please exclude DNA repair from the report.", "E0", [1, 2, 4, 5]),
            ("Could you exclude DNA repair from the summary?", "E0", [1, 2, 4, 5]),
            ("Summarize the report except GO:0000001.", "E0", [1, 3, 4, 5]),
            ('Summarize the report, omitting "DNA repair".', "E0", [1, 2, 4, 5]),
            (
                "Summarize the report excluding Glucose homeostasis and Iron transport.",
                ["E0", "E1"],
                [3, 4, 5],
            ),
            (
                "Summarize the report except DNA repair, Iron transport, and Glucose homeostasis.",
                ["E0", "E1", "E2"],
                [4, 5],
            ),
        ]:
            with self.subTest(question=question):
                packet = self.packet(question)
                wire = dict(requests=[summary(exclusion)])
                schema = validator(packet)
                schema.validate(wire)
                parsed = decode_calls(wire)
                self.assertEqual(validate_contract(parsed, packet), [])
                selected = selected_entities(parsed["requests"][0], packet)
                self.assertEqual([v["id"] for v in selected], [f"R{i}" for i in expected])
                wrong = dict(requests=[summary("R5")])
                self.assertFalse(schema.is_valid(wrong))
                errors = validate_contract(decode_calls(wrong), packet)
                self.assertIn("UNREQUESTED_EXCLUSION", [e["code"] for e in errors])
                if exclusion:
                    self.assertFalse(schema.is_valid(dict(requests=[summary()])))

    def test_omission_is_not_a_scientific_question(self):
        for question in ("Can the findings exclude DNA repair?", "Does this exclude DNA repair?"):
            packet = self.packet(question)
            self.assertEqual(packet["input_constraints"]["exclude_refs"], [])
            self.assertEqual(packet["input_constraints"]["explicit_subjects"], ["E0"])

    def test_ambiguous_pronoun(self):
        packet = make_packet("Report its score.", {}, ConversationState(case_id="case"))
        self.assertIn("AMBIGUOUS_OR_MISSING_REFERENT", [e["code"] for e in packet["errors"]])

    def test_summary_combined_with_tissue_and_validation(self):
        packet = self.packet(
            "Describe the tissue, summarize this report and suggest an independent test."
        )
        wire = dict(
            requests=[
                dict(operation="tissue_summary", report_ref="R0"),
                summary(),
                dict(operation="prospective_validation", subject_ref="R0"),
            ]
        )
        validator(packet).validate(wire)
        parsed = decode_calls(wire)
        self.assertEqual(validate_contract(parsed, packet), [])
        self.assertEqual(
            [r["operation"] for r in parsed["requests"]], ["tissue", "report", "validation"]
        )
        self.assertEqual(parsed["requests"][1]["exclude_refs"], [])
