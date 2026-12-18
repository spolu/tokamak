import runpy
from unittest.mock import Mock

import pytest

from e0 import manifest, upload, upload_remaining


def test_remaining_transfer_only(tmp_path):
    rows = manifest.runs()
    sizes = upload_remaining.remaining()
    assert sizes | upload.RUNS == {r["id"]: r["listed_bytes"] for r in rows}
    assert sizes.keys().isdisjoint(upload.RUNS)
    assert len({r["id"] for r in rows if r["geometry_role"] == "test"} & sizes.keys()) == 16
    with pytest.raises(ValueError):
        manifest.admission("00008", pilot=False)
    ids = tmp_path / "ids.txt"
    for wrong in [list(sizes)[:-1], [*sizes, "00036"], ["00000", *list(sizes)[:-1]]]:
        ids.write_text("\n".join(wrong))
        with pytest.raises(ValueError, match="exact complement"):
            upload_remaining.remaining(ids)


def test_remaining_sender_selects_only_one_ticket(tmp_path, monkeypatch):
    script = tmp_path / "upload.py"
    script.write_text(upload_remaining.sender())
    sender = runpy.run_path(str(script))
    assert sender["RUNS"] == upload_remaining.remaining()
    assert sender["PIN"] == manifest.PIN
    assert sender["PART"] == upload.PART
    read_ticket = Mock()
    transfer = Mock()
    env = sender["main"].__globals__
    monkeypatch.setitem(env, "ticket", read_ticket)
    monkeypatch.setitem(env, "upload", transfer)
    for sid in ("00000", "00008", "00179", "00251"):
        path = tmp_path / upload.name(sid)
        path.touch()
        read_ticket.return_value = {"items": {sid: "selected"}}
        sender["main"]([str(path)])
        read_ticket.assert_called_once_with(tmp_path / "tickets" / f"{sid}.ticket.gz")
        assert transfer.call_args.args[1:] == (path.name, sender["RUNS"][sid], "selected")
        read_ticket.reset_mock()
    with pytest.raises(sender["UploadError"], match="Not a requested archive"):
        sender["main"]([upload.name("00036")])
    read_ticket.assert_not_called()
