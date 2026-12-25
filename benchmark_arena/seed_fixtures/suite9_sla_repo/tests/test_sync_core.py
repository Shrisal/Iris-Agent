import hashlib, unittest
from cfg.loader import parse_cfg
from state.machine import can_transition
from checksum.digest import compute_checksum
from pipeline.runner import run_job

class TestSyncCore(unittest.TestCase):
    def test_cfg_timeout_int(self): self.assertEqual(parse_cfg({"timeout": " 45 "})["timeout"], 45)
    def test_cfg_timeout_default(self): self.assertEqual(parse_cfg({})["timeout"], 30)
    def test_state_pending_running(self): self.assertTrue(can_transition("PENDING", "RUNNING"))
    def test_state_pending_done_blocked(self): self.assertFalse(can_transition("PENDING", "DONE"))
    def test_state_running_done(self): self.assertTrue(can_transition("RUNNING", "DONE"))
    def test_checksum_sha256(self):
        exp = hashlib.sha256(b"hello").hexdigest()
        self.assertEqual(compute_checksum("hello"), exp)
    def test_runner_ok(self):
        sig = hashlib.sha256(b"abc").hexdigest()
        r = run_job({"timeout": "15"}, "RUNNING", "DONE", "abc", sig)
        self.assertTrue(r["ok"])

if __name__ == "__main__":
    unittest.main()
