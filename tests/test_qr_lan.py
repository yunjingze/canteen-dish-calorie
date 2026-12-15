"""The header QR must point a phone at the LAN address even on localhost."""
import socket
import unittest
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