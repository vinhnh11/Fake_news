import asyncio
import ipaddress
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crawler.article_crawler import validate_url


def run_async(coro):
    return asyncio.run(coro)


class ValidateUrlTests(unittest.TestCase):
    def test_rejects_localhost(self):
        with self.assertRaises(ValueError):
            run_async(validate_url("http://localhost/news"))

    def test_rejects_ipv4_loopback(self):
        with self.assertRaises(ValueError):
            run_async(validate_url("http://127.0.0.1/news"))

    def test_rejects_ipv6_loopback(self):
        with self.assertRaises(ValueError):
            run_async(validate_url("http://[::1]/news"))

    def test_rejects_hostname_that_resolves_to_private_ip(self):
        async def fake_resolve(_hostname):
            return {ipaddress.ip_address("10.0.0.10")}

        with patch("crawler.article_crawler._resolve_hostname_addresses", fake_resolve):
            with self.assertRaises(ValueError):
                run_async(validate_url("https://example.com/article"))

    def test_allows_hostname_that_resolves_to_public_ip(self):
        async def fake_resolve(_hostname):
            return {ipaddress.ip_address("93.184.216.34")}

        with patch("crawler.article_crawler._resolve_hostname_addresses", fake_resolve):
            self.assertTrue(run_async(validate_url("https://example.com/article")))


if __name__ == "__main__":
    unittest.main()
