"""The header QR must point a phone at the LAN address even on localhost."""
import os
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from foodcls import app as A


class LanUrlsTest(unittest.TestCase):
    def test_route_address_comes_first_and_fake_addresses_are_skipped(self):
        infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.19.1", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.17.185.8", 0)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.17.185.8", 0)),
        ]
        with patch.object(A, "_route_ipv4", return_value="10.17.185.8"), \
             patch("socket.getaddrinfo", return_value=infos):
            self.assertEqual(
                A._lan_urls(8000),
                ["http://10.17.185.8:8000", "http://192.168.19.1:8000"],
            )

    def test_endpoint_returns_first_lan_url(self):
        from fastapi.testclient import TestClient
        with patch.object(A, "_lan_urls", return_value=["http://10.17.185.8:8000"]):
            body = TestClient(A.app).get("/api/lan_urls").json()
        self.assertEqual(body["url"], "http://10.17.185.8:8000/")
        self.assertEqual(body["urls"], ["http://10.17.185.8:8000/"])

    def test_endpoint_reports_none_without_a_lan_address(self):
        from fastapi.testclient import TestClient
        with patch.object(A, "_lan_urls", return_value=[]):
            body = TestClient(A.app).get("/api/lan_urls").json()
        self.assertIsNone(body["url"])
        self.assertEqual(body["urls"], [])


class ShareUrlTest(unittest.TestCase):
    def test_public_file_beats_lan(self):
        from fastapi.testclient import TestClient
        with patch.object(A, "_public_url", return_value="https://demo.trycloudflare.com/"), \
             patch.object(A, "_lan_urls", return_value=["http://10.0.0.2:8000"]):
            body = TestClient(A.app).get("/api/share_url").json()
        self.assertEqual(body["url"], "https://demo.trycloudflare.com/")
        self.assertEqual(body["public"], "https://demo.trycloudflare.com/")
        self.assertEqual(body["lan"], ["http://10.0.0.2:8000/"])

    def test_without_tunnel_share_url_falls_back_to_lan(self):
        from fastapi.testclient import TestClient
        with patch.object(A, "_public_url", return_value=None), \
             patch.object(A, "_lan_urls", return_value=["http://10.0.0.2:8000"]):
            body = TestClient(A.app).get("/api/share_url").json()
        self.assertEqual(body["url"], "http://10.0.0.2:8000/")
        self.assertIsNone(body["public"])

    def test_public_url_reads_env_and_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "public_url.txt"
            path.write_text("https://one.trycloudflare.com\n", encoding="utf-8")
            with patch.object(A, "PUBLIC_URL_FILE", path), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FOODCLS_PUBLIC_URL", None)
                self.assertEqual(A._public_url(), "https://one.trycloudflare.com/")
            path.write_text("not a url", encoding="utf-8")
            with patch.object(A, "PUBLIC_URL_FILE", path), patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FOODCLS_PUBLIC_URL", None)
                self.assertIsNone(A._public_url())
            with patch.object(A, "PUBLIC_URL_FILE", Path(td) / "missing.txt"), \
                 patch.dict(os.environ, {"FOODCLS_PUBLIC_URL": "https://two.example/"}):
                self.assertEqual(A._public_url(), "https://two.example/")