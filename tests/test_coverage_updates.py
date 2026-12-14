"""Offline-safe tests for PyPI and packaged-app update checks."""
from __future__ import annotations

from auralite import bundle
from auralite.studio import updates
from auralite.studio.updates import UpdateInfo, check_for_update, version_tuple


def test_version_parsing_and_newer_comparison():
    assert version_tuple("v2.21.0rc2+cpu") == (2, 21, 0)
    assert version_tuple("2026.12.13.5.9") == (2026, 12, 13, 5)
    assert version_tuple("nightly") == ()
    assert UpdateInfo("2.0.0", latest="2.0.1").newer
    assert not UpdateInfo("2.0.1", latest="2.0.1").newer
    assert not UpdateInfo("2.0.0").newer


def test_update_messages_cover_error_latest_pypi_and_app_scenarios(monkeypatch):
    err = UpdateInfo("2.0.0", error="TimeoutError")
    assert "TimeoutError" in err.message()

    same = UpdateInfo("2.0.0", latest="2.0.0")
    assert "latest version" in same.message()

    pypi = UpdateInfo("2.0.0", latest="2.1.0")
    monkeypatch.setattr(bundle, "update_hint", lambda **kwargs: "pip upgrade instruction")
    monkeypatch.setattr(updates, "RELEASES_URL", "https://release.invalid")
    message = pypi.message()
    assert "pip upgrade instruction" in message and "What is new" in message

    app_without_asset = UpdateInfo("2.0.0", latest="2.1.0", app=True)
    monkeypatch.setattr(bundle, "platform_tag", lambda: "windows-x64")
    message = app_without_asset.message()
    assert "windows-x64" in message and "check again later" in message

    app_download = UpdateInfo("2.0.0", latest="2.1.0", app=True, download="https://zip")
    monkeypatch.setattr(bundle, "update_hint", lambda target, app: f"download {target} app={app}")
    assert "download https://zip app=True" in app_download.message()


def test_fetch_builds_request_decodes_json_and_propagates_errors(monkeypatch):
    observed = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"info":{"version":"2.4.0"}}'

    def urlopen(request, timeout):
        observed["url"] = request.full_url
        observed["headers"] = dict(request.header_items())
        observed["timeout"] = timeout
        return Response()

    monkeypatch.setattr(updates.urllib.request, "urlopen", urlopen)
    assert updates._fetch("https://pypi.invalid", 1.25) == {"info": {"version": "2.4.0"}}
    assert observed["url"] == "https://pypi.invalid"
    assert observed["headers"] == {"Accept": "application/json", "User-agent": "auralite-studio"}
    assert observed["timeout"] == 1.25


def test_app_download_selects_matching_asset_and_ignores_bad_assets(monkeypatch):
    monkeypatch.setattr(bundle, "zip_name", lambda version: f"AuraLite-{version}.zip")
    release = {"assets": [None, {"name": "other.zip", "browser_download_url": "x"},
                            {"name": "AuraLite-2.3.zip", "browser_download_url": "https://zip"}]}
    assert updates._app_download(release, "2.3") == "https://zip"
    assert updates._app_download({"assets": []}, "2.3") == ""
    assert updates._app_download({"assets": [{"name": "AuraLite-2.3.zip"}]}, "2.3") == ""
    assert updates._app_download({}, "2.3") == ""


def test_check_for_update_pyPI_and_missing_nested_payloads(monkeypatch):
    monkeypatch.setattr(bundle, "packaged", lambda: False)
    observed = []
    result = check_for_update("2.0.0", timeout=2.0, fetch=lambda url, timeout: (
        observed.append((url, timeout)) or {"info": {"version": "2.1.0"}}
    ))
    assert result.latest == "2.1.0" and result.newer and not result.app
    assert observed == [(updates.UPDATE_URL, 2.0)]

    for payload in (None, {}, {"info": None}, {"info": {"version": None}}):
        result = check_for_update("2.0.0", fetch=lambda *_args, data=payload: data, app=False)
        assert result.latest == "" and not result.newer


def test_check_for_update_packaged_app_and_asset(monkeypatch):
    calls = []
    monkeypatch.setattr(bundle, "packaged", lambda: True)
    monkeypatch.setattr(bundle, "zip_name", lambda version: f"AuraLite-{version}.zip")
    release = {"tag_name": "v2.5.0", "assets": [
        {"name": "AuraLite-2.5.0.zip", "browser_download_url": "https://download"}
    ]}
    result = check_for_update(None, timeout=3, fetch=lambda url, timeout: calls.append((url, timeout)) or release)
    assert result.current
    assert result.app and result.latest == "2.5.0" and result.download == "https://download"
    assert calls == [(updates.APP_UPDATE_URL, 3)]

    for release_without_tag in ({}, {"tag_name": "v2.5.0", "assets": []}):
        result = check_for_update("2.0.0", fetch=lambda *_args, obj=release_without_tag: obj, app=True)
        assert result.latest in ("", "2.5.0")
        assert result.download == ""


def test_check_for_update_converts_fetch_failure_to_unknown():
    def fail(*_args):
        raise OSError("offline")

    result = check_for_update("2.0.0", fetch=fail, app=False)
    assert result.error == "OSError" and result.latest == ""
    assert "OSError" in result.message()
