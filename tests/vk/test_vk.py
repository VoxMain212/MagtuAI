from collections import deque
from http.client import IncompleteRead
import subprocess
import sys
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
import unittest
from unittest.mock import Mock, patch

from magtuai.vk import VkConfig, run_vk
from magtuai.vk.client import PollSession, VkClient, VkError
from magtuai.vk.runner import (ASK_SHORTER, ASK_TEXT, UNAVAILABLE, MessageRouter,
                                _run, incoming, split_reply)

CONFIG = VkConfig(18, "fake-test-key")


def msg(text="Где расписание?", **overrides):
    return {"type": "message_new", "group_id": CONFIG.group_id,
            "object": {"message": {"peer_id": 7, "from_id": 7, "text": text,
                                   "id": 36, "conversation_message_id": 13, **overrides}}}


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.transport = Mock()
        self.answer = Mock(return_value="Расписание — https://example.org/schedule")
        self.router = MessageRouter(CONFIG.group_id, self.answer, self.transport)

    def test_incoming_to_callback_and_same_peer_once(self):
        self.router.event(msg(" Где расписание? "))
        self.router.event(msg(id=0))
        self.answer.assert_called_once_with("Где расписание?")
        peer, body, rid = self.transport.send.call_args.args
        self.assertEqual((peer, body), (7, self.answer.return_value))
        self.assertGreater(rid, 0)
        self.assertEqual(self.transport.send.call_count, 1)

    def test_ignore_unsupported_or_nonpersonal_events(self):
        for event in [None, {"type": "message_new"}, msg(out=1), msg(is_bot=True),
                      msg(from_id=-2), msg(peer_id=2_000_000_001), msg(action={ "type": "chat_invite_user"}),
                      msg(conversation_message_id=0, id=0),
                      dict(msg(), group_id=19), dict(msg(), type="message_reply")]:
            self.router.event(event)
        self.answer.assert_not_called()
        self.transport.send.assert_not_called()

    def test_legacy_global_id_fallback(self):
        self.assertEqual(incoming(CONFIG.group_id, msg(conversation_message_id=0)),
                         (7, "id", 36, "Где расписание?"))

    def test_empty_attachment_and_too_long_do_not_call_model(self):
        self.router.event(msg("  ", attachments=[{"type": "photo"}]))
        self.router.event(msg("x" * 1501, conversation_message_id=14))
        self.assertEqual([c.args[1] for c in self.transport.send.call_args_list],
                         [ASK_TEXT, ASK_SHORTER])
        self.answer.assert_not_called()

    def test_callback_exception_does_not_leak_and_next_event_works(self):
        self.answer.side_effect = [RuntimeError("FAKE-VALUE-MUST-NOT-BE-LOGGED"), "Готово"]
        with self.assertLogs("magtuai.vk", "WARNING") as logs:
            self.router.event(msg())
        self.router.event(msg(conversation_message_id=14))
        self.assertNotIn("FAKE-VALUE", "\n".join(logs.output))
        self.assertEqual([c.args[1] for c in self.transport.send.call_args_list],
                         [UNAVAILABLE, "Готово"])

    def test_keep_links_when_splitting_and_distinct_ids(self):
        link = "https://example.org/schedule"
        self.answer.return_value = "a" * 3490 + " " + link + " " + "b" * 3501
        self.router.event(msg())
        args = [c.args for c in self.transport.send.call_args_list]
        self.assertTrue(all(len(x[1]) <= 3500 for x in args))
        self.assertEqual(sum(link in x[1] for x in args), 1)
        self.assertEqual(len({x[2] for x in args}), len(args))
        self.assertEqual("".join(x[1] for x in args).replace(" ", ""),
                         self.answer.return_value.replace(" ", ""))
        with self.assertRaises(ValueError):
            split_reply("https://example.org/" + "z" * 3500)

    def test_resume_only_failed_part_using_same_id(self):
        self.answer.return_value = "x" * 3500 + " " + "y" * 40
        self.transport.send.side_effect = [None, VkError("messages.send", 6, retryable=True), None]
        with self.assertLogs("magtuai.vk", "WARNING"):
            self.router.event(msg())
        self.router.retry_pending()
        self.router.event(msg())
        calls = [c.args for c in self.transport.send.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[-1], calls[-2])
        self.assertNotEqual(calls[0][2], calls[1][2])
        self.answer.assert_called_once()

    @patch("magtuai.vk.runner.DONE_LIMIT", 2)
    def test_fifo_eviction_keeps_recent_duplicates_and_pending_delivery(self):
        self.transport.send.side_effect = [VkError("messages.send", "network", retryable=True)] + [None] * 5
        with self.assertLogs("magtuai.vk", "WARNING"):
            self.router.event(msg())
        for ident in (14, 15, 16, 15, 16):
            self.router.event(msg(conversation_message_id=ident))
        self.assertEqual(len(self.router._done), 2)
        self.assertEqual(self.answer.call_count, 4)
        self.router.retry_pending()
        self.assertEqual(self.transport.send.call_args_list[0], self.transport.send.call_args_list[-1])
        self.assertEqual(self.answer.call_count, 4)
        self.router.event(msg(conversation_message_id=14))
        self.assertEqual(self.answer.call_count, 5)
        self.assertEqual(len(self.router._done), 2)

    def test_perm_failure_is_not_retried(self):
        self.transport.send.side_effect = VkError("messages.send", 901)
        with self.assertLogs("magtuai.vk", "WARNING"):
            self.router.event(msg())
        self.router.retry_pending()
        self.router.event(msg())
        self.transport.send.assert_called_once()


class TransportTests(unittest.TestCase):
    def test_send_uses_identical_payload_and_bounded_retries(self):
        wire = Mock(side_effect=[URLError("private"), {"error": {"error_code": 6}}, {"response": 37}])
        sleep = Mock()
        VkClient(CONFIG, request=wire, sleep=sleep).send(7, "Ответ", 91)
        payloads = [parse_qs(c.args[0].data.decode()) for c in wire.call_args_list]
        self.assertEqual(len(payloads), 3)
        self.assertTrue(all(p == payloads[0] for p in payloads))
        self.assertEqual(payloads[0]["random_id"], ["91"])
        self.assertEqual(wire.call_args.args[0].get_method(), "POST")
        self.assertEqual(sleep.call_count, 2)

    def test_truncated_send_reuses_payload_and_answer(self):
        wire = Mock(side_effect=[IncompleteRead(b"partial"), {"response": 1}])
        answer = Mock(return_value="OK")
        router = MessageRouter(CONFIG.group_id, answer, VkClient(CONFIG, request=wire, sleep=Mock()))
        router.event(msg())
        answer.assert_called_once()
        self.assertEqual(wire.call_count, 2)
        self.assertEqual(wire.call_args_list[0].args[0].data, wire.call_args_list[1].args[0].data)

    def test_truncated_poll_recovers_after_retry_limit(self):
        wire = Mock(side_effect=[
            {"response": {"server": "https://lp.vk.com/test", "key": "private", "ts": 2}},
            *[IncompleteRead(b"private") for _ in range(3)],
            {"ts": "3", "updates": [msg()]}, {"response": 1}, KeyboardInterrupt(),
        ])
        answer, retry_sleep, recovery_sleep = Mock(return_value="OK"), Mock(), Mock()
        client = VkClient(CONFIG, request=wire, sleep=retry_sleep)
        with self.assertRaises(KeyboardInterrupt), self.assertLogs("magtuai.vk", "WARNING") as logs:
            _run(CONFIG, answer, client, sleep=recovery_sleep)
        self.assertNotIn("private", str(logs.output))
        self.assertEqual(retry_sleep.call_count, 2)
        recovery_sleep.assert_called_once_with(1.0)
        self.assertEqual(len({c.args[0].full_url for c in wire.call_args_list[1:5]}), 1)
        answer.assert_called_once()

    def test_network_failure_hides_exception_details(self):
        wire = Mock(side_effect=URLError("private fake token"))
        with self.assertRaises(VkError) as caught:
            VkClient(CONFIG, request=wire, sleep=Mock()).session()
        self.assertEqual(wire.call_count, 3)
        self.assertNotIn("fake token", str(caught.exception))
        self.assertNotIn(CONFIG.token, repr(CONFIG))

    def test_poll_sends_only_temporary_key(self):
        wire = Mock(side_effect=[{"response": {"server": "https://lp.vk.com/test",
                                                  "key": "ephemeral", "ts": 2}},
                                 {"ts": "3", "updates": []}])
        client = VkClient(CONFIG, request=wire, sleep=Mock())
        client.poll(client.session())
        req, timeout = wire.call_args.args
        self.assertGreater(timeout, 25)
        args = parse_qs(urlsplit(req.full_url).query)
        self.assertEqual(args["ts"], ["2"])
        self.assertEqual(args["key"], ["ephemeral"])
        self.assertNotIn("access_token", args)

    def test_invalid_poll_destination_does_not_trigger_request(self):
        wire = Mock()
        with self.assertRaises(VkError):
            VkClient(CONFIG, request=wire).poll(PollSession("https://example.org/", "private", "1"))
        wire.assert_not_called()

    def test_loop_updates_and_recovers_cursor(self):
        transport = Mock()
        transport.session.side_effect = [PollSession("https://lp.vk.com/test", "a", "1"),
                                         PollSession("https://lp.vk.com/test", "b", "9"),
                                         PollSession("https://lp.vk.com/test", "c", "20")]
        transport.poll.side_effect = deque([{"failed": 1, "ts": "2"}, {"failed": 2},
                                           VkError("long_poll", "network", retryable=True),
                                           {"ts": "3", "updates": [msg(), msg()]}, {"failed": 3},
                                           KeyboardInterrupt()])
        answer = Mock(return_value="Готово")
        with self.assertRaises(KeyboardInterrupt), self.assertLogs("magtuai.vk", "WARNING"):
            _run(CONFIG, answer, transport, sleep=Mock())
        self.assertEqual([c.args[0].ts for c in transport.poll.call_args_list],
                         ["1", "2", "2", "2", "3", "20"])
        self.assertEqual(transport.poll.call_args_list[2].args[0].key, "b")
        answer.assert_called_once()
        transport.send.assert_called_once()

    def test_public_loop_accepts_interrupt(self):
        with patch("magtuai.vk.runner.VkClient") as client:
            client.return_value.session.side_effect = KeyboardInterrupt
            self.assertIsNone(run_vk(CONFIG, lambda _: "unused"))


class EntryPointTests(unittest.TestCase):
    def test_offline_entry_point(self):
        p = subprocess.run([sys.executable, "-m", "magtuai.vk"],
                           capture_output=True, text=True, timeout=10, check=True)
        self.assertIn("https://example.org/schedule", p.stdout)
        self.assertIn(ASK_TEXT, p.stdout)
        self.assertEqual(p.stdout.count("Ответ "), 3)
