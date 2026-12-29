"""Check a clean HTTP refusal without importing or retaining the rejected upload."""
from email.message import Message
from http import HTTPStatus
from io import BytesIO
from unittest.mock import Mock

import pytest

from web_ui import create_server


@pytest.fixture
def handler():
    with create_server("127.0.0.1", 0, controller=Mock()) as srv:
        obj = object.__new__(srv.RequestHandlerClass)
        obj.headers = Message()
        obj.connection = Mock()
        obj._send_json = Mock()
        obj.rfile = BytesIO(b"x" * 65537)
        obj.close_connection = False
        yield obj


def test_rejection_is_sent_before_discarding_only_the_declared_bytes(handler):
    handler.headers["Content-Length"] = "32832"
    handler._send_json.side_effect = lambda *args: pytest.fail("late reply") if handler.rfile.tell() else None
    handler._reject_upload({"error": "busy"}, HTTPStatus.CONFLICT)
    handler._send_json.assert_called_once_with({"error": "busy"}, HTTPStatus.CONFLICT)
    assert handler.close_connection and handler.rfile.tell() == 32832
    assert all(0 < c.args[0] <= 0.15 for c in handler.connection.settimeout.call_args_list)


@pytest.mark.parametrize("lengths,extra", [
    ([], None), (["1", "1"], None), (["invalid"], None), (["-1"], None), (["65537"], None),
    (["1"], ("Transfer-Encoding", "chunked")), (["1"], ("Expect", "100-continue")),
])
def test_no_drain_when_framing_is_unknown_or_file_is_large(handler, lengths, extra):
    for value in lengths:
        handler.headers["Content-Length"] = value
    if extra:
        handler.headers[extra[0]] = extra[1]
    handler._reject_upload({}, HTTPStatus.FORBIDDEN)
    assert handler.close_connection and handler.rfile.tell() == 0
    handler.connection.settimeout.assert_not_called()
    handler._send_json.assert_called_once_with({}, HTTPStatus.FORBIDDEN)


@pytest.mark.parametrize("early", [b"", TimeoutError(), ConnectionResetError()])
def test_cooperative_client_can_stop_sending_after_refusal(handler, early):
    handler.headers["Content-Length"] = "128"
    handler.rfile = Mock()
    handler.rfile.read1.side_effect = [b"head", early]
    handler._reject_upload({}, HTTPStatus.FORBIDDEN)
    assert handler.rfile.read1.call_count == 2
    handler._send_json.assert_called_once_with({}, HTTPStatus.FORBIDDEN)
