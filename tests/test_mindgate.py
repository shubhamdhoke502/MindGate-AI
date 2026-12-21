import gc
import io
import json
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from modules.app import MindGateEngine
from modules.chunk_cache import ChunkCacheManager
from modules.chat_history import ChatHistoryManager
from modules.container import ContainerMemoryManager
from modules.parser import parse_pdf_production_grade
from modules.vector_db import VectorStoreManager
from ui import app_server


class ParserTests(unittest.TestCase):
    def test_pdf_chunks_have_page_and_extracted_line_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lines.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((72, 72), "\n".join(
                    f"Evidence line {number}" for number in range(1, 11)
                ))
                pdf.save(path)

            chunks = parse_pdf_production_grade(str(path))

        self.assertEqual([chunk["metadata"]["line_start"] for chunk in chunks], [1, 7])
        self.assertEqual([chunk["metadata"]["line_end"] for chunk in chunks], [8, 10])
        self.assertTrue(all(chunk["metadata"]["page_number"] == 1 for chunk in chunks))
        self.assertIn("Evidence line 10", chunks[-1]["text"])
        self.assertEqual(chunks[0]["metadata"]["total_pages"], 1)
        self.assertGreater(chunks[0]["metadata"]["file_size_bytes"], 0)
        self.assertEqual(chunks[0]["metadata"]["language_detected"], "en")
        self.assertGreater(chunks[0]["metadata"]["character_count"], 0)
        self.assertTrue(chunks[0]["metadata"]["upload_timestamp"])

    def test_docx_ingestion_retains_unicode_paragraphs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.docx"
            document = Document()
            document.add_paragraph("मराठी माहिती")
            document.add_paragraph("Hindi जानकारी")
            document.save(path)

            chunks = parse_pdf_production_grade(str(path))

        self.assertEqual(len(chunks), 1)
        self.assertIn("मराठी", chunks[0]["text"])
        self.assertIn("जानकारी", chunks[0]["text"])
        self.assertEqual(chunks[0]["metadata"]["line_start"], 1)
        self.assertEqual(chunks[0]["metadata"]["line_end"], 2)
        self.assertEqual(chunks[0]["metadata"]["language_detected"], "hi")

    def test_marathi_script_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "marathi.txt"
            path.write_text("मळा आणि मराठी माहिती", encoding="utf-8")

            chunks = parse_pdf_production_grade(str(path))

        self.assertEqual(chunks[0]["metadata"]["language_detected"], "mr")


class RetrievalTests(unittest.TestCase):
    def test_semantic_lexical_expansion_retrieves_related_wording(self):
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStoreManager(storage_dir=directory)
            store.upsert_chunks([{
                "chunk_id": "refund-period",
                "text": "A reimbursement is permitted for fourteen calendar days after purchase.",
                "metadata": {"file_name": "policy.txt", "page_number": 1, "line_start": 1, "line_end": 1},
            }])
            engine = MindGateEngine.__new__(MindGateEngine)
            engine.vector_store = store
            engine.latest_uploaded_file = "policy.txt"
            result = engine.retrieve_relevant_chunks(
                "How long is the refund validity period?",
                active_doc="policy.txt",
            )
            store.close()

        self.assertTrue(result)
        self.assertIn("fourteen calendar days", result[0]["text"])

    def test_multi_section_query_retrieves_evidence_for_both_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStoreManager(storage_dir=directory)
            store.upsert_chunks([
                {
                    "chunk_id": "section-2",
                    "text": "Section 2 requires two signatures for approval.",
                    "metadata": {"file_name": "rules.txt", "page_number": 2, "line_start": 1, "line_end": 1},
                },
                {
                    "chunk_id": "section-5",
                    "text": "Section 5 requires board review before implementation.",
                    "metadata": {"file_name": "rules.txt", "page_number": 5, "line_start": 1, "line_end": 1},
                },
            ])
            engine = MindGateEngine.__new__(MindGateEngine)
            engine.vector_store = store
            engine.latest_uploaded_file = "rules.txt"
            result = engine.retrieve_relevant_chunks(
                "Compare Section 2 and Section 5",
                active_doc="rules.txt",
            )
            result_text = "\n".join(chunk["text"] for chunk in result)
            store.close()

        self.assertIn("Section 2", result_text)
        self.assertIn("Section 5", result_text)

    def test_general_multi_part_question_retrieves_each_clause(self):
        deadline_chunk = {
            "chunk_id": "deadline",
            "text": "The project deadline is 30 June.",
            "metadata": {"file_name": "plan.pdf", "page_number": 1},
        }
        owner_chunk = {
            "chunk_id": "owner",
            "text": "The project owner is the Operations team.",
            "metadata": {"file_name": "plan.pdf", "page_number": 2},
        }

        class ClauseStore:
            def query_similar_chunks(self, query, top_k, file_name_filter):
                matches = []
                if "deadline" in query:
                    matches.append(deadline_chunk)
                if "owner" in query:
                    matches.append(owner_chunk)
                return matches

            def get_all_chunks_for_file(self, file_name, limit):
                return []

        engine = MindGateEngine.__new__(MindGateEngine)
        engine.vector_store = ClauseStore()
        engine.latest_uploaded_file = "plan.pdf"

        result = engine.retrieve_relevant_chunks(
            "When is the deadline and who is the owner?",
            active_doc="plan.pdf",
        )

        self.assertEqual(
            {chunk["chunk_id"] for chunk in result},
            {"deadline", "owner"},
        )

    def test_prompt_adapts_to_evidence_and_comparison_intents(self):
        engine = MindGateEngine.__new__(MindGateEngine)
        engine.latest_uploaded_file = "report.pdf"
        engine.container_memory = ContainerMemoryManager
        chunks = [
            {
                "text": "Section 2 allows remote work.",
                "metadata": {"file_name": "report.pdf", "page_number": 2, "line_start": 3, "line_end": 5},
            },
            {
                "text": "Section 5 requires office attendance.",
                "metadata": {"file_name": "report.pdf", "page_number": 5, "line_start": 8, "line_end": 10},
            },
        ]

        prompt, citations = engine._build_prompt_and_citations(
            "Compare Section 2 and Section 5",
            chunks,
            "report.pdf",
        )

        self.assertIn("Compare the relevant sections explicitly", prompt)
        self.assertEqual(len(citations), 2)
        self.assertEqual(citations[0]["page"], 2)
        self.assertIn("Section 2", citations[0]["citation_text"])

    def test_followup_prompt_includes_recent_turns_for_reference_resolution(self):
        engine = MindGateEngine.__new__(MindGateEngine)
        engine.latest_uploaded_file = "report.pdf"
        engine.get_chat_history = lambda: [
            {
                "role": "user",
                "content": "Explain the Secure Token service.",
                "file_name": "report.pdf",
            },
            {
                "role": "assistant",
                "content": "It verifies login tokens and supports revocation.",
                "file_name": "report.pdf",
            },
            {
                "role": "user",
                "content": "What are its advantages?",
                "file_name": "report.pdf",
            },
        ]
        chunks = [{
            "text": "The service supports token revocation.",
            "metadata": {"file_name": "report.pdf", "page_number": 2},
        }]

        prompt, _ = engine._build_prompt_and_citations(
            "What are its advantages?",
            chunks,
            "report.pdf",
        )

        self.assertIn("Explain the Secure Token service.", prompt)
        self.assertIn("supports revocation", prompt)
        self.assertIn("reference resolution only", prompt)
        self.assertIn("not document evidence", prompt)

    def test_followup_context_does_not_cross_selected_documents(self):
        history = [
            {
                "role": "user",
                "content": "Explain the other document's process.",
                "file_name": "other.pdf",
            },
            {
                "role": "assistant",
                "content": "The other process uses an approval key.",
                "file_name": "other.pdf",
            },
            {
                "role": "user",
                "content": "What are its advantages?",
                "file_name": "report.pdf",
            },
        ]

        interpretation = MindGateEngine._interpret_query(
            "What are its advantages?",
            history,
            active_doc="report.pdf",
        )

        self.assertTrue(interpretation["followup"])
        self.assertIsNone(interpretation["followup_context"])
        self.assertEqual(
            interpretation["resolved"],
            "What are its advantages?",
        )
    def test_bm25_is_local_and_never_escapes_requested_document(self):
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStoreManager(storage_dir=directory)
            store.upsert_chunks([
                {
                    "chunk_id": "alpha",
                    "text": "The contract sets a royalty rate of five percent.",
                    "metadata": {
                        "file_name": "contract.pdf",
                        "page_number": 2,
                        "line_start": 3,
                        "line_end": 5,
                        "bbox": [1, 2, 3, 4],
                    },
                },
                {
                    "chunk_id": "beta",
                    "text": "The revenue report lists quarterly sales.",
                    "metadata": {"file_name": "report.pdf", "page_number": 1},
                },
            ])

            result = store.query_similar_chunks("royalty rate", file_name_filter="contract.pdf")
            missing = store.query_similar_chunks("quarterly sales", file_name_filter="missing.pdf")
            only_stop_words = store.query_similar_chunks("what is the")
            docs = store.list_documents()

            del store
            gc.collect()

        self.assertEqual([item["chunk_id"] for item in result], ["alpha"])
        self.assertEqual(result[0]["metadata"]["bbox"], [1, 2, 3, 4])
        self.assertEqual(missing, [])
        self.assertEqual(only_stop_words, [])
        self.assertEqual(docs, ["contract.pdf", "report.pdf"])

    def test_workspace_indexes_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = VectorStoreManager(storage_dir=str(root / "first"))
            second = VectorStoreManager(storage_dir=str(root / "second"))
            first.upsert_chunks([{
                "chunk_id": "same-name",
                "text": "private phrase in workspace one",
                "metadata": {"file_name": "notes.txt"},
            }])
            second.upsert_chunks([{
                "chunk_id": "same-name",
                "text": "different private phrase in workspace two",
                "metadata": {"file_name": "notes.txt"},
            }])

            first_result = first.query_similar_chunks("one", file_name_filter="notes.txt")
            second_result = second.query_similar_chunks("one", file_name_filter="notes.txt")
            del first, second
            gc.collect()

        self.assertEqual(len(first_result), 1)
        self.assertEqual(second_result, [])

    def test_reindex_replaces_stale_chunks_for_changed_document(self):
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStoreManager(storage_dir=directory)
            store.replace_document("notes.txt", [{
                "chunk_id": "old",
                "text": "retired phrase",
                "metadata": {"file_name": "notes.txt"},
            }])
            store.replace_document("notes.txt", [{
                "chunk_id": "new",
                "text": "current phrase",
                "metadata": {"file_name": "notes.txt"},
            }])

            old = store.query_similar_chunks("retired", file_name_filter="notes.txt")
            current = store.query_similar_chunks("current", file_name_filter="notes.txt")
            store.close()

        self.assertEqual(old, [])
        self.assertEqual([item["chunk_id"] for item in current], ["new"])

    def test_hindi_and_marathi_terms_are_searchable(self):
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStoreManager(storage_dir=directory)
            store.upsert_chunks([
                {
                    "chunk_id": "hindi",
                    "text": "ग्राहक को चौदह दिन में वापसी मिलेगी",
                    "metadata": {"file_name": "hindi.txt"},
                },
                {
                    "chunk_id": "marathi",
                    "text": "ग्राहकाला चौदा दिवसांत परतावा मिळेल",
                    "metadata": {"file_name": "marathi.txt"},
                },
            ])
            hindi = store.query_similar_chunks("चौदह दिन", file_name_filter="hindi.txt")
            marathi = store.query_similar_chunks("चौदा दिवसांत", file_name_filter="marathi.txt")
            store.close()

        self.assertEqual([item["chunk_id"] for item in hindi], ["hindi"])
        self.assertEqual([item["chunk_id"] for item in marathi], ["marathi"])

    def test_answer_archiving_supports_workspace_recall(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = MindGateEngine(workspace_dir=directory)
            engine._archive_answer(
                "Refund requests are allowed within 14 days.",
                [{"file_name": "policy.pdf", "page": 2, "lines": "5-7"}],
            )
            recall = engine.container_memory.handle_at_trigger("refund")
            engine.vector_store.close()

        self.assertEqual(recall["matching_documents"], [])
        self.assertEqual(len(recall["matching_highlights"]), 1)
        self.assertEqual(recall["matching_highlights"][0]["page"], 2)
        self.assertEqual(recall["matching_highlights"][0]["line_range"], "5-7")

    def test_selected_document_is_never_replaced_with_global_search(self):
        class FakeVectorStore:
            def __init__(self):
                self.calls = []

            def query_similar_chunks(self, query, top_k, file_name_filter):
                self.calls.append(file_name_filter)
                return []

            def get_all_chunks_for_file(self, file_name, limit):
                return []

        engine = MindGateEngine.__new__(MindGateEngine)
        engine.vector_store = FakeVectorStore()
        engine.latest_uploaded_file = "other.pdf"

        result = engine.retrieve_relevant_chunks("specific question", "selected.pdf")

        self.assertEqual(result, [])
        self.assertEqual(engine.vector_store.calls, ["selected.pdf"])

    def test_cache_key_includes_source_name(self):
        with tempfile.TemporaryDirectory() as directory:
            first_path = Path(directory) / "first.txt"
            second_path = Path(directory) / "second.txt"
            first_path.write_text("identical", encoding="utf-8")
            second_path.write_text("identical", encoding="utf-8")
            cache = ChunkCacheManager(cache_dir=str(Path(directory) / "cache"))

            self.assertNotEqual(
                cache._get_file_hash(str(first_path)),
                cache._get_file_hash(str(second_path)),
            )

    def test_chat_history_serializes_concurrent_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            history = ChatHistoryManager(workspace_dir=directory)
            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(
                    lambda index: history.save_message("user", f"message {index}"),
                    range(40),
                ))
            messages = history.get_all_messages()

        self.assertEqual(len(messages), 40)

    def test_corrupt_chat_history_and_memory_are_recovered(self):
        with tempfile.TemporaryDirectory() as directory:
            history = ChatHistoryManager(workspace_dir=directory)
            history_path = Path(history.history_file)
            history_path.write_text("{not valid json", encoding="utf-8")

            history.save_message("user", "Recovered message")
            self.assertEqual(history.get_all_messages()[0]["content"], "Recovered message")

            memory = ContainerMemoryManager(
                storage_dir=str(Path(directory) / ".mindgate"),
                workspace_id="memory",
            )
            Path(memory.memory_file).write_text("{not valid json", encoding="utf-8")

            recall = memory.handle_at_trigger("")

        self.assertEqual(recall["matching_documents"], [])
        self.assertEqual(recall["matching_highlights"], [])

    def test_deleted_storage_directory_is_recreated_for_active_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "policy.txt"
            source.write_text("Refunds are available within fourteen days.", encoding="utf-8")
            engine = MindGateEngine(workspace_dir=str(workspace))
            engine.ingest_document(str(source))

            engine.vector_store.close()
            shutil.rmtree(workspace / ".mindgate", ignore_errors=True)
            engine.vector_store._ensure_database_present()
            engine.ingest_document(str(source))
            result = engine.vector_store.query_similar_chunks("fourteen days", file_name_filter="policy.txt")
            engine.close()

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["metadata"]["file_name"], "policy.txt")

    def test_active_document_fallback_handles_paraphrased_questions(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = MindGateEngine(workspace_dir=directory)
            engine.vector_store.upsert_chunks([
                {
                    "chunk_id": "policy-1",
                    "text": "Refund requests are accepted within fourteen calendar days.",
                    "metadata": {"file_name": "policy.pdf", "page_number": 2, "line_start": 5, "line_end": 7},
                }
            ])

            result = engine.retrieve_relevant_chunks("How long are refund requests valid?", active_doc="policy.pdf")
            engine.vector_store.close()

        self.assertEqual(len(result), 1)
        self.assertIn("fourteen calendar days", result[0]["text"])

    def test_remote_ollama_endpoint_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            MindGateEngine(ollama_host="https://example.com")

    def test_ollama_failure_is_not_returned_as_a_successful_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "policy.txt"
            source.write_text("Refunds are available within fourteen days.", encoding="utf-8")
            engine = MindGateEngine(workspace_dir=str(workspace))
            engine.ingest_document(str(source))

            with patch("modules.app.urllib.request.urlopen", side_effect=URLError("offline")):
                with self.assertRaisesRegex(RuntimeError, "Ollama"):
                    engine.ask("How long are refunds available?", active_doc="policy.txt")
            engine.vector_store.close()

    def test_sync_output_limit_is_not_archived_as_a_complete_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            source = workspace / "policy.txt"
            source.write_text(
                "Refunds are available within fourteen days.",
                encoding="utf-8",
            )
            engine = MindGateEngine(workspace_dir=str(workspace))
            engine.ingest_document(str(source))
            response = io.BytesIO(json.dumps({
                "response": "Refunds are available within",
                "done": True,
                "done_reason": "length",
            }).encode("utf-8"))

            with patch.object(engine, "_ensure_ollama_model_available"):
                with patch("modules.app.urllib.request.urlopen", return_value=response):
                    with self.assertRaisesRegex(RuntimeError, "output length limit"):
                        engine.ask(
                            "How long are refunds available?",
                            active_doc="policy.txt",
                        )

            history = engine.get_chat_history()
            engine.close()

        self.assertEqual([message["role"] for message in history], ["user"])


class PageRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.store = VectorStoreManager(storage_dir=self.directory.name)
        self.store.upsert_chunks([
            {
                "chunk_id": "report-p1",
                "text": "The opening paragraph concerns a sapphire policy.",
                "metadata": {
                    "file_name": "report.pdf",
                    "page_number": 1,
                    "line_start": 1,
                    "line_end": 1,
                },
            },
            {
                "chunk_id": "report-p2",
                "text": "Amber evidence appears only on this sheet.",
                "metadata": {
                    "file_name": "report.pdf",
                    "page_number": 2,
                    "line_start": 1,
                    "line_end": 1,
                },
            },
            {
                "chunk_id": "report-p3",
                "text": "Cobalt provisions conclude the report.",
                "metadata": {
                    "file_name": "report.pdf",
                    "page_number": 3,
                    "line_start": 1,
                    "line_end": 1,
                },
            },
            {
                "chunk_id": "other-p2",
                "text": "Another document also mentions amber evidence.",
                "metadata": {
                    "file_name": "other.pdf",
                    "page_number": 2,
                    "line_start": 1,
                    "line_end": 1,
                },
            },
        ])
        self.engine = MindGateEngine.__new__(MindGateEngine)
        self.engine.vector_store = self.store
        self.engine.latest_uploaded_file = "report.pdf"

    def tearDown(self):
        self.store.close()
        self.directory.cleanup()

    def test_page_two_retrieval_uses_metadata_not_page_text_terms(self):
        result = self.engine.retrieve_relevant_chunks(
            "What is written on page 2?",
            active_doc="report.pdf",
        )

        self.assertEqual([chunk["chunk_id"] for chunk in result], ["report-p2"])
        self.assertTrue(all(chunk["metadata"]["page_number"] == 2 for chunk in result))
        self.assertNotIn("opening paragraph", result[0]["text"])

    def test_page_reference_supports_common_natural_language_forms(self):
        cases = [
            ("What is written on page 2?", 2),
            ("Explain the second page", 2),
            ("Summarize page 3 of this PDF", 3),
            ("Explain the 2nd page of this document", 2),
            ("What does page number two say?", 2),
        ]

        for query, expected_page in cases:
            with self.subTest(query=query):
                result = self.engine.retrieve_relevant_chunks(query, active_doc="report.pdf")
                self.assertTrue(result)
                self.assertEqual(
                    {chunk["metadata"]["page_number"] for chunk in result},
                    {expected_page},
                )

    def test_unrelated_numbers_do_not_become_page_constraints(self):
        result = self.engine.retrieve_relevant_chunks(
            "Explain section 2 and the sapphire policy",
            active_doc="report.pdf",
        )

        self.assertTrue(result)
        self.assertEqual({chunk["metadata"]["page_number"] for chunk in result}, {1})

    def test_queries_without_page_reference_keep_normal_retrieval(self):
        result = self.engine.retrieve_relevant_chunks(
            "What does the sapphire policy say?",
            active_doc="report.pdf",
        )

        self.assertTrue(result)
        self.assertEqual({chunk["metadata"]["page_number"] for chunk in result}, {1})

    def test_missing_page_keeps_existing_no_context_response(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = MindGateEngine(workspace_dir=directory)
            engine.vector_store.upsert_chunks([{
                "chunk_id": "report-p1",
                "text": "Only page one has extractable text.",
                "metadata": {"file_name": "report.pdf", "page_number": 1},
            }])

            with patch(
                "modules.app.urllib.request.urlopen",
                side_effect=URLError("Unexpected inference request."),
            ):
                events = list(engine.ask_stream(
                    "What is written on page 2?",
                    active_doc="report.pdf",
                ))
            history = engine.get_chat_history()
            engine.close()

        payloads = [
            json.loads(line[6:])
            for event in events
            for line in event.splitlines()
            if line.startswith("data: ")
        ]
        self.assertIn(
            "Is document me is question ka context nahi mila.",
            [payload.get("token") for payload in payloads],
        )
        self.assertEqual([message["role"] for message in history], ["user", "assistant"])


class StreamingIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.engine = MindGateEngine(workspace_dir=self.directory.name)
        self.engine.vector_store.upsert_chunks([{
            "chunk_id": "policy-p1",
            "text": "Refunds are available within fourteen days.",
            "metadata": {
                "file_name": "policy.pdf",
                "page_number": 1,
                "line_start": 1,
                "line_end": 1,
            },
        }])

    def tearDown(self):
        self.engine.close()
        self.directory.cleanup()

    @staticmethod
    def _line(response="", done=False, done_reason=None):
        payload = {"response": response, "done": done}
        if done_reason is not None:
            payload["done_reason"] = done_reason
        return (json.dumps(payload) + "\n").encode("utf-8")

    @staticmethod
    def _payloads(events):
        return [
            json.loads(line[6:])
            for event in events
            for line in event.splitlines()
            if line.startswith("data: ")
        ]

    def _run_mocked_stream(self, stream):
        with patch.object(self.engine, "_ensure_ollama_model_available"):
            with patch("modules.app.urllib.request.urlopen", return_value=stream):
                return list(self.engine.ask_stream(
                    "How long are refunds available?",
                    active_doc="policy.pdf",
                ))

    def _saved_highlights(self):
        return self.engine.container_memory.handle_at_trigger("")["matching_highlights"]

    def test_valid_terminal_event_archives_complete_stream(self):
        stream = io.BytesIO(
            self._line("Refunds are available", done=False)
            + self._line(" for fourteen days.", done=True, done_reason="stop")
        )

        payloads = self._payloads(self._run_mocked_stream(stream))
        assistant_messages = [
            message for message in self.engine.get_chat_history()
            if message["role"] == "assistant"
        ]

        self.assertEqual(
            "".join(payload.get("token", "") for payload in payloads),
            "Refunds are available for fourteen days.",
        )
        self.assertEqual(len(assistant_messages), 1)
        self.assertEqual(
            assistant_messages[0]["content"],
            "Refunds are available for fourteen days.",
        )
        self.assertEqual(len(self._saved_highlights()), 1)

    def test_stream_without_terminal_event_is_incomplete_and_not_archived(self):
        stream = io.BytesIO(self._line("Partial answer", done=False))

        payloads = self._payloads(self._run_mocked_stream(stream))

        self.assertTrue(any("terminal event" in payload.get("error", "") for payload in payloads))
        self.assertEqual(
            [message["role"] for message in self.engine.get_chat_history()],
            ["user"],
        )
        self.assertEqual(self._saved_highlights(), [])

    def test_stream_exception_is_reported_without_archiving_partial_output(self):
        class FailingStream:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def __iter__(self):
                yield StreamingIntegrityTests._line("Partial answer", done=False)
                raise OSError("connection dropped")

        payloads = self._payloads(self._run_mocked_stream(FailingStream()))

        self.assertTrue(any("connection dropped" in payload.get("error", "") for payload in payloads))
        self.assertEqual(
            [message["role"] for message in self.engine.get_chat_history()],
            ["user"],
        )
        self.assertEqual(self._saved_highlights(), [])

    def test_output_length_finish_reason_is_reported_and_not_archived(self):
        stream = io.BytesIO(
            self._line("Truncated answer", done=True, done_reason="length")
        )

        payloads = self._payloads(self._run_mocked_stream(stream))

        self.assertTrue(any("length limit" in payload.get("error", "") for payload in payloads))
        self.assertEqual(
            [message["role"] for message in self.engine.get_chat_history()],
            ["user"],
        )
        self.assertEqual(self._saved_highlights(), [])


class DocumentUnderstandingEvaluationTests(unittest.TestCase):
    def test_long_overview_context_is_split_into_bounded_batches(self):
        engine = MindGateEngine.__new__(MindGateEngine)
        chunks = [
            {
                "text": f"Evidence block {index}. " + ("detail " * 900),
                "metadata": {
                    "file_name": "large-report.pdf",
                    "page_number": index + 1,
                    "line_start": 1,
                    "line_end": 8,
                },
            }
            for index in range(3)
        ]

        batches = engine._split_context_batches(chunks, max_characters=8000)

        self.assertGreaterEqual(len(batches), 2)
        for batch in batches:
            self.assertLessEqual(
                sum(len(str(chunk.get("text") or "")) for chunk in batch),
                8000,
            )

    def test_long_overview_uses_map_reduce_and_preserves_citations(self):
        engine = MindGateEngine.__new__(MindGateEngine)
        engine.latest_uploaded_file = "large-report.pdf"
        chunks = [
            {
                "text": f"Evidence block {index}. " + ("detail " * 900),
                "metadata": {
                    "file_name": "large-report.pdf",
                    "page_number": index + 1,
                    "line_start": 1,
                    "line_end": 8,
                },
            }
            for index in range(3)
        ]
        calls = []

        def fake_sync(prompt, num_predict=None):
            calls.append((prompt, num_predict))
            if "batch 1" in prompt.casefold():
                return "Batch one finding."
            if "batch 2" in prompt.casefold():
                return "Batch two finding."
            return "Batch three finding."

        engine._generate_sync_prompt = fake_sync
        prompt, citations, ready = engine._prepare_generation_context(
            "Explain everything written in this PDF",
            chunks,
            "large-report.pdf",
        )

        self.assertTrue(ready)
        self.assertGreaterEqual(len(calls), 2)
        self.assertIn("MAP/REDUCE CONTEXT", prompt)
        self.assertIn("Batch one finding.", prompt)
        self.assertEqual(len(citations), 3)

    def test_broad_overview_keeps_middle_chunks_in_retrieval_and_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            store = VectorStoreManager(storage_dir=directory)
            chunks = [
                {
                    "chunk_id": f"overview-{index}",
                    "text": f"Section {index} contains unique finding number {index}.",
                    "metadata": {
                        "file_name": "large-report.pdf",
                        "page_number": index + 1,
                        "line_start": 1,
                        "line_end": 1,
                    },
                }
                for index in range(24)
            ]
            engine = MindGateEngine.__new__(MindGateEngine)
            engine.vector_store = store
            engine.latest_uploaded_file = "large-report.pdf"
            store.upsert_chunks(chunks)

            retrieved = engine.retrieve_relevant_chunks(
                "Explain everything written in this PDF",
                active_doc="large-report.pdf",
            )
            prompt, _ = engine._build_prompt_and_citations(
                "Explain everything written in this PDF",
                retrieved,
                "large-report.pdf",
            )
            store.close()

        retrieved_ids = {chunk["chunk_id"] for chunk in retrieved}
        self.assertEqual(retrieved_ids, {chunk["chunk_id"] for chunk in chunks})
        self.assertIn("unique finding number 12", prompt)

    def test_prompt_discloses_when_context_budget_omits_document_chunks(self):
        engine = MindGateEngine.__new__(MindGateEngine)
        engine.latest_uploaded_file = "large-report.pdf"
        chunks = [
            {
                "text": f"Evidence block {index}. " + ("detail " * 900),
                "metadata": {
                    "file_name": "large-report.pdf",
                    "page_number": index + 1,
                    "line_start": 1,
                    "line_end": 8,
                },
            }
            for index in range(3)
        ]

        prompt, _ = engine._build_prompt_and_citations(
            "Explain everything written in this PDF",
            chunks,
            "large-report.pdf",
        )

        self.assertIn("CONTEXT LIMITATION", prompt)
        self.assertIn("cannot claim this is a complete document explanation", prompt)


class ApiBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.original_workspaces = app_server.WORKSPACES_DIR
        self.original_engines = app_server._engines
        app_server.WORKSPACES_DIR = Path(self.directory.name) / "workspaces"
        app_server._engines = {}
        self.client = TestClient(app_server.app, base_url="http://127.0.0.1")

    def tearDown(self):
        self.client.close()
        for engine in app_server._engines.values():
            engine.vector_store.close()
        app_server._engines = self.original_engines
        app_server.WORKSPACES_DIR = self.original_workspaces
        gc.collect()
        self.directory.cleanup()

    def test_workspace_traversal_and_unsupported_upload_are_rejected(self):
        traversal = self.client.post(
            "/workspace/init", data={"workspace_id": "..%5coutside"}
        )
        unsupported = self.client.post(
            "/upload",
            files={"file": ("payload.exe", b"not a document")},
        )

        self.assertEqual(traversal.status_code, 400)
        self.assertEqual(unsupported.status_code, 415)
        self.assertFalse((Path(self.directory.name).parent / "outside").exists())

    def test_document_count_and_pdf_page_limits_are_enforced(self):
        uploads = Path(self.directory.name) / "workspaces" / "limited" / "uploads"
        uploads.mkdir(parents=True)
        for index in range(app_server.MAX_WORKSPACE_DOCUMENTS):
            (uploads / f"existing-{index}.txt").write_text("existing", encoding="utf-8")

        count_limit = self.client.post(
            "/upload",
            files={"file": ("eleventh.txt", b"content")},
            data={"workspace_id": "limited"},
        )
        (uploads / "existing-9.txt").unlink()

        with pymupdf.open() as document:
            for _ in range(app_server.MAX_WORKSPACE_PDF_PAGES + 1):
                document.new_page()
            pdf_bytes = document.tobytes()
        page_limit = self.client.post(
            "/upload",
            files={"file": ("too-many-pages.pdf", pdf_bytes)},
            data={"workspace_id": "limited"},
        )

        self.assertEqual(count_limit.status_code, 413)
        self.assertEqual(page_limit.status_code, 413)

    def test_upload_size_limit_is_enforced(self):
        response = self.client.post(
            "/upload",
            files={
                "file": (
                    "too-large.txt",
                    b"x" * (app_server.MAX_UPLOAD_BYTES + 1),
                )
            },
            data={"workspace_id": "size_limit"},
        )

        self.assertEqual(response.status_code, 413)
        self.assertFalse(
            (Path(self.directory.name) / "workspaces" / "size_limit" / "uploads" / "too-large.txt").exists()
        )

    def test_cross_origin_mutations_are_rejected(self):
        response = self.client.post(
            "/workspace/init",
            data={"workspace_id": "isolated_test"},
            headers={"origin": "https://attacker.example"},
        )

        self.assertEqual(response.status_code, 403)

    def test_blank_chat_query_is_rejected(self):
        response = self.client.post("/chat", json={"query": "   "})

        self.assertEqual(response.status_code, 422)

    def test_document_upload_and_restore_list_work_without_ollama(self):
        response = self.client.post(
            "/upload",
            files={"file": ("notes.txt", b"Private workspace fact, number 381.")},
            data={"workspace_id": "isolated_test"},
        )
        previous_engine = app_server._engines.pop("isolated_test")
        previous_engine.vector_store.close()
        listing = self.client.get("/documents", params={"workspace_id": "isolated_test"})
        restored_chunks = app_server._engines["isolated_test"].vector_store.query_similar_chunks(
            "381", file_name_filter="notes.txt"
        )
        answer = self.client.post(
            "/chat",
            json={
                "query": "not present in the document",
                "workspace_id": "isolated_test",
                "active_pdf": "notes.txt",
            },
        )
        streamed = self.client.post(
            "/chat/stream",
            json={
                "query": "absent topic",
                "workspace_id": "isolated_test",
                "active_pdf": "notes.txt",
            },
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(listing.status_code, 200)
        self.assertEqual(listing.json()["documents"][0]["file_name"], "notes.txt")
        self.assertEqual(len(restored_chunks), 1)
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertEqual(
            answer.json()["result"]["answer"],
            "Is document me is question ka context nahi mila.",
        )
        history = self.client.get("/history", params={"workspace_id": "isolated_test"})
        self.assertEqual(history.status_code, 200)
        history_messages = history.json()["history"]
        self.assertEqual(len(history_messages), 4)
        self.assertTrue(all(message["file_name"] == "notes.txt" for message in history_messages))
        self.assertEqual(streamed.status_code, 200)
        self.assertIn("Is document me is question ka context nahi mila.", streamed.text)

    def test_pdf_upload_indexes_and_serves_inline_for_citations(self):
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 72), "The agreement allows a 21-day review period.")
            pdf_bytes = document.tobytes()

        upload = self.client.post(
            "/upload",
            files={"file": ("agreement.pdf", pdf_bytes)},
            data={"workspace_id": "pdf_test"},
        )
        document_response = self.client.get(
            "/documents/agreement.pdf",
            params={"workspace_id": "pdf_test"},
        )
        engine = app_server._engines["pdf_test"]
        retrieved = engine.vector_store.query_similar_chunks(
            "21-day review period", file_name_filter="agreement.pdf"
        )

        self.assertEqual(upload.status_code, 200, upload.text)
        self.assertEqual(upload.json()["ingest_result"]["total_chunks_indexed"], 1)
        self.assertEqual(document_response.status_code, 200)
        self.assertEqual(document_response.headers["content-type"], "application/pdf")
        self.assertEqual(document_response.headers["content-disposition"], "inline")
        self.assertTrue(document_response.content.startswith(b"%PDF-"))
        self.assertEqual(retrieved[0]["metadata"]["page_number"], 1)


if __name__ == "__main__":
    unittest.main()
