import unittest
from types import SimpleNamespace
import providers


class ProviderTests(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(set(providers.models), set(providers.PROVIDERS))
        for pid, ids in providers.models.items():
            self.assertEqual(len(ids), len(set(ids)))
            if pid not in providers.LOCAL:
                self.assertTrue(ids)
            for mid in ids:
                self.assertNotIn("|", mid)

    def test_route_filter(self):
        for pid in providers.DISCOVER - providers.LOCAL:
            self.assertFalse(providers.eligible(pid, {"id": "paid"}))
        self.assertFalse(providers.eligible("ollama", {"name":"abc","id":"abc","remote_host":"cloud"}))
        self.assertFalse(providers.eligible("vercel", {"id":"paid","type":"language","pricing":{"input":"0","output":"1"}}))
        self.assertTrue(providers.eligible("openrouter", {"id":"openrouter/free"}))
        self.assertTrue(providers.eligible("aihubmix", {"id":"test-free"}))

    def test_key_not_returned(self):
        self.addCleanup(providers.sessions.pop, "groq", None)
        providers.configure("groq","unit-test-secret","")
        self.assertNotIn("unit-test-secret",str(providers.catalog()))
        with self.assertRaises(ValueError):
            providers.configure("cloudflare","test","../bad")

    def test_unknown_model_denied(self):
        with self.assertRaisesRegex(ValueError, "unavailable"):
            list(providers.stream("openrouter","unlisted",[],lambda:False))

    def test_binary_denied(self):
        part = SimpleNamespace(text=None)
        with self.assertRaisesRegex(ValueError, "text files"):
            self.addCleanup(providers.sessions.pop, "groq", None)
            providers.configure("groq","test","")
            list(providers.stream("groq",providers.models["groq"][0],
                                  [SimpleNamespace(parts=[part])],lambda:False))


if __name__ == "__main__":
    unittest.main()
