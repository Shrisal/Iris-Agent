from cfg.loader import parse_cfg
from state.machine import can_transition
from checksum.verify import verify_checksum

def run_job(raw_cfg: dict, src: str, dst: str, payload: str, sig: str) -> dict:
    cfg = parse_cfg(raw_cfg)
    ok_state = can_transition(src, dst)
    ok_sig = verify_checksum(payload, sig)
    return {"timeout": cfg["timeout"], "ok_state": ok_state, "ok_sig": ok_sig, "ok": isinstance(cfg["timeout"], int) and ok_state and ok_sig}
