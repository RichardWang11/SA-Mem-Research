import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
from openai import BadRequestError

from experiments.rebuild_memblock import (
    MODEL, block_messages, event_bounds, extract_block, format_block, main, make_session, read_rows, rebuild,
)


def box(block_id, session_id, start, end):
    return {"block_id": block_id,
            "coverage": {"session_id": session_id, "start_idx": start, "end_idx": end}}


def completion(text, *, usage=True):
    return SimpleNamespace(
        model=MODEL,
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=6) if usage else None,
    )


class RebuildMemBlockTest(unittest.TestCase):
    def test_all_datasets_use_selected_route_and_separate_outputs(self):
        invocations = []
        def record(args, client):
            invocations.append((args.dataset, args.output_dir, args.api_route, args.resume))
            return {}

        argv = ["rebuild_memblock", "--cohort", "cohort.json", "--dataset", "all",
                "--output-dir", "runs", "--api-route", "relayrouter", "--resume"]
        settings = {"TSM_JUDGE_API_KEY": "test-key", "TSM_JUDGE_BASE_URL": "https://relay.example/v1"}
        with (patch.object(sys, "argv", argv), patch.dict("os.environ", settings),
              patch("experiments.rebuild_memblock._try_load_dotenv"),
              patch("experiments.rebuild_memblock.rebuild", side_effect=record),
              patch("experiments.rebuild_memblock.OpenAI") as create_client):
            main()
        self.assertEqual(invocations, [
            (dataset, Path("runs") / f"{dataset}_m1", "relayrouter", True)
            for dataset in ("locomo", "halumem", "longmemeval")
        ])
        self.assertEqual(create_client.call_args.kwargs["base_url"], settings["TSM_JUDGE_BASE_URL"])
        self.assertEqual(create_client.call_args.kwargs["api_key"], settings["TSM_JUDGE_API_KEY"])

    def test_event_time_is_separate_from_session_time_and_bound_to_source(self):
        session = make_session("0", "session_1", "2024-03-01", "2024-03-02", [
            {"speaker": "Mia", "text": "I ran yesterday.", "time": "2024-03-01", "dia_id": "D1:1"},
            {"speaker": "Max", "text": "Good for you.", "dia_id": "D1:2"},
        ])
        block = box(7, session.session_id, 1, 2)
        event = {"description": "Mia ran.", "type": "OCCURRENCE", "source_ids": [1],
                 "time_expression": "yesterday", "time_source_id": 1}
        response = {"topic": "Running", "keywords": ["running"], "events": [event]}
        row = format_block(session, block, block_messages(session, block), response)
        memory = row["events"][0]
        self.assertEqual(row["coverage"], block["coverage"])
        self.assertEqual(row["block_id"], 7)
        self.assertEqual(memory["source_ids"], [1])
        self.assertEqual(memory["source_dia_ids"], ["D1:1"])
        self.assertEqual(memory["time_metadata"], {
            "observedTime": "2024-03-02", "originalExpression": "yesterday",
            "startTime": "2024-02-29", "endTime": "2024-02-29", "granularity": "day",
        })
        self.assertEqual(row["temporal_index"]["block_event_start_time"], "2024-02-29")
        self.assertIn("2024-03-01 Mia: I ran yesterday.", row["features"]["content_text"])

        event["time_expression"] = "tomorrow"
        row = format_block(session, block, block_messages(session, block), response)
        self.assertEqual(row["events"][0]["time_metadata"]["originalExpression"], "tomorrow")
        self.assertNotIn("startTime", row["events"][0]["time_metadata"])
        self.assertEqual(row["temporal_index"]["block_event_start_time"], "Unknown")

    def test_temporal_expressions(self):
        self.assertEqual(event_bounds("last Thursday", "2024-03-07"), ("2024-02-29", "2024-02-29"))
        self.assertEqual(event_bounds("from 2024-02-28 to 2024-03-02", "Unknown"),
                         ("2024-02-28", "2024-03-02"))
        self.assertEqual(event_bounds("before March 1, 2024", "Unknown"), (None, "2024-02-29"))
        for expr, anchor in [("in June", "Unknown"), ("yesterday", "Unknown"),
                             ("recently", "2024-03-01"), ("2024-02-30", "2024-03-01"),
                             ("from 2024-03-02 to 2024-02-28", "Unknown")]:
            with self.subTest(expression=expr):
                self.assertEqual(event_bounds(expr, anchor), (None, None))

    def test_malformed_events_do_not_discard_block_or_valid_siblings(self):
        session = make_session("0", "session_6", "2024-03-01", "2024-03-01", [
            {"speaker": "Mia", "text": "I ran yesterday.", "dia_id": "D6:16"},
        ] * 16)
        block = box(18, session.session_id, 16, 16)
        response = {"topic": "Running", "keywords": [], "events": [
            {"description": "Mia ran.", "type": "event", "source_ids": ["1"],
             "time_expression": "yesterday", "time_source_id": "1"},
            {"description": "Mia likes running.", "type": "preference", "source_ids": [16]},
            {"description": "Unsupported source.", "type": "ATTRIBUTE", "source_ids": [99]},
            {"description": "Missing source.", "type": "ATTRIBUTE"},
            {"description": None, "type": "STATE", "source_ids": [16]},
        ]}
        row = format_block(session, block, block_messages(session, block), response)
        self.assertEqual(row["coverage"], block["coverage"])
        self.assertEqual(row["events_count"], 2)
        self.assertEqual(row["events"][0]["source_ids"], [16])
        self.assertEqual(row["events"][0]["time_metadata"]["startTime"], "2024-02-29")
        self.assertEqual(row["events"][0]["event_temporal_type"], "OCCURRENCE")
        self.assertEqual(row["events"][1]["event_temporal_type"], "STATE")
        self.assertIn("Mia: I ran yesterday.", row["features"]["content_text"])
        self.assertEqual(row["event_validation"], {
            "repaired_block_relative_sources": 1,
            "inferred_event_type": 1,
            "discarded_invalid_sources": 2,
            "discarded_invalid_description": 1,
        })

    def test_content_filter_preserves_dialogue_and_other_400_errors_fail(self):
        session = make_session("0", "session_1", "2024-01-01", "2024-01-01",
                               [{"role": "user", "text": "Original message."}])
        block = box(18, session.session_id, 1, 1)
        http_response = httpx.Response(400, request=httpx.Request("POST", "https://api.example/v1"))
        filtered = BadRequestError("Filtered", response=http_response,
                                   body={"error": {"code": "content_filter"}})
        other = BadRequestError("Model unavailable", response=http_response,
                                body={"error": {"code": "model_not_found"}})
        filtered_completion = completion(None)
        filtered_completion.choices[0].finish_reason = "content_filter"
        request = Mock(side_effect=[filtered, filtered_completion, other])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=request)))
        with TemporaryDirectory() as temp:
            usage = Path(temp) / "usage.jsonl"
            for _ in range(2):
                result = extract_block(client, MODEL, session, block, usage)
                self.assertEqual(result["coverage"], block["coverage"])
                self.assertEqual(result["extraction_status"], "content_filtered")
                self.assertEqual(result["events"], [])
                self.assertIn("Original message.", result["features"]["content_text"])
            with self.assertRaisesRegex(RuntimeError, "Model unavailable"):
                extract_block(client, MODEL, session, block, usage)
            rows = list(read_rows(usage))
            self.assertEqual([r["status"] for r in rows], ["content_filtered", "content_filtered", "failed"])
            self.assertIsNone(rows[0]["in"])
            self.assertEqual(rows[1]["in"], 12)
            self.assertEqual(request.call_count, 3)

    def test_invalid_json_leaves_partial_session_out_and_resumes(self):
        prepared = []
        for i in range(2):
            sid = f"session_{i + 1}"
            session = make_session("0", sid, "2024-01-01", "2024-01-01", [
                {"role": "user", "text": "Hello"}, {"role": "assistant", "text": "Hello"},
            ])
            prepared.append((session, [box(2 * i, sid, 1, 1), box(2 * i + 1, sid, 2, 2)]))
        valid = json.dumps({"topic": "", "keywords": [], "events": []})
        request = Mock(side_effect=[
            completion(valid), completion(valid), completion(valid), completion("{"),
            completion(valid), completion(valid, usage=False),
        ])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=request)))

        with TemporaryDirectory() as temp, patch(
            "experiments.rebuild_memblock.prepare_sessions", return_value=prepared
        ):
            output = Path(temp) / "run"
            cohort = Path(temp) / "cohort.json"
            cohort.write_text("{}", encoding="utf-8")
            args = SimpleNamespace(output_dir=output, cohort=cohort, dataset="locomo",
                                   llm_model=MODEL, limit_sessions=None, resume=False, api_route="openai")
            with self.assertRaisesRegex(RuntimeError, "session_2"):
                rebuild(args, client)
            self.assertEqual([r["block_id"] for r in read_rows(output / "final_boxes_content.jsonl")],
                             [0, 1])
            args.resume = True
            summary = rebuild(args, client)
            self.assertEqual([r["block_id"] for r in read_rows(output / "final_boxes_content.jsonl")],
                             [0, 1, 2, 3])
            self.assertEqual(summary["sessions_completed"], 2)
            self.assertEqual(summary["chat_requests"], 6)
            self.assertEqual(summary["chat_failed"], 1)
            self.assertEqual(summary["usage_missing"], 1)
            self.assertEqual(summary["prompt_tokens"], 60)
            self.assertEqual(summary["completion_tokens"], 30)
            rebuild(args, client)
            self.assertEqual(request.call_count, 6)
            self.assertEqual(request.call_args.kwargs["response_format"], {"type": "json_object"})
            self.assertNotIn("tools", request.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
