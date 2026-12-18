import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "studio"))

from remote_control import (  # noqa: E402
    BASE_LOCKOUT_SECONDS,
    MAX_IP_FAILS_PER_WINDOW,
    MAX_TOTAL_FAILS,
    PAIR_TOKEN_TTL_SECONDS,
    RemoteController,
)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class TestRemoteControl(unittest.TestCase):
    def setUp(self) -> None:
        self.clock = FakeClock(1000.0)
        self.rc = RemoteController(port=8780, bind_host="0.0.0.0", clock=self.clock)

    def test_valid_pin_accepted(self) -> None:
        st = self.rc.enable()
        pin = st["pin"]
        res = self.rc.check_pin_attempt(pin, client_ip="192.168.1.50")
        self.assertTrue(res["ok"])
        self.assertEqual(res["status_code"], 200)
        self.assertTrue(res["sid"])

        allowed, is_loc = self.rc.is_authorized("192.168.1.50", f"lora_remote_sid={res['sid']}")
        self.assertTrue(allowed)
        self.assertFalse(is_loc)

    def test_five_bad_pins_block_even_good_pin_then_exponential_backoff(self) -> None:
        st = self.rc.enable()
        pin = st["pin"]
        bad = "000000" if pin != "000000" else "999999"

        for i in range(MAX_IP_FAILS_PER_WINDOW - 1):
            r = self.rc.check_pin_attempt(bad, client_ip="192.168.1.60")
            self.assertFalse(r["ok"], f"attempt {i+1}")
            self.assertEqual(r["status_code"], 401)

        # 5e échec -> 429 pour 60 s
        r5 = self.rc.check_pin_attempt(bad, client_ip="192.168.1.60")
        self.assertFalse(r5["ok"])
        self.assertEqual(r5["status_code"], 429)
        self.assertEqual(r5["retry_after_s"], int(BASE_LOCKOUT_SECONDS))

        # 6e tentative avec le BON PIN pendant le blocage -> toujours 429
        r6 = self.rc.check_pin_attempt(pin, client_ip="192.168.1.60")
        self.assertFalse(r6["ok"])
        self.assertEqual(r6["status_code"], 429)
        self.assertGreater(r6["retry_after_s"], 0)

        # Après 60 s -> déblocage ; une 2e série de 5 échecs double le délai à 120 s
        self.clock.advance(BASE_LOCKOUT_SECONDS + 0.1)
        for _ in range(MAX_IP_FAILS_PER_WINDOW - 1):
            self.assertEqual(self.rc.check_pin_attempt(bad, client_ip="192.168.1.60")["status_code"], 401)
        r10 = self.rc.check_pin_attempt(bad, client_ip="192.168.1.60")
        self.assertEqual(r10["status_code"], 429)
        self.assertEqual(r10["retry_after_s"], int(BASE_LOCKOUT_SECONDS * 2))

        # Après 120 s -> le bon PIN repasse
        self.clock.advance(BASE_LOCKOUT_SECONDS * 2 + 0.1)
        ok_res = self.rc.check_pin_attempt(pin, client_ip="192.168.1.60")
        self.assertTrue(ok_res["ok"])

    def test_twenty_total_failures_disable_and_regenerate(self) -> None:
        st = self.rc.enable()
        old_pin = st["pin"]
        old_pair_url = st["pair_url"]
        bad = "000000" if old_pin != "000000" else "999999"

        # 4 IPs × 5 échecs = 20 échecs au total
        last_res = None
        for ip_idx in range(4):
            ip = f"192.168.1.{100 + ip_idx}"
            for _ in range(5):
                last_res = self.rc.check_pin_attempt(bad, client_ip=ip)

        assert last_res is not None
        self.assertFalse(last_res["ok"])
        self.assertTrue(last_res.get("disabled"))
        st_after = self.rc.status(include_secret=True)
        self.assertFalse(st_after["enabled"])
        self.assertEqual(st_after["lockout_reason"], "Télécommande coupée après trop d'essais")
        self.assertNotIn("pin", st_after)

        # Réactivation remet les compteurs à zéro et génère un nouveau jeton
        st_re = self.rc.enable()
        self.assertTrue(st_re["enabled"])
        self.assertIsNone(st_re["lockout_reason"])
        self.assertNotEqual(st_re["pair_url"], old_pair_url)
        self.assertTrue(self.rc.check_pin_attempt(st_re["pin"], client_ip="192.168.1.100")["ok"])

    def test_pair_token_expires_after_10_minutes(self) -> None:
        st = self.rc.enable()
        token = st["pair_url"].split("?pair=")[1]

        # Valide avant 10 min
        self.clock.advance(PAIR_TOKEN_TTL_SECONDS - 1.0)
        self.assertIsNotNone(self.rc.check_pair_token(token))

        # Refusé après 10 min
        self.clock.advance(2.0)
        self.assertIsNone(self.rc.check_pair_token(token))

    def test_localhost_always_authorized(self) -> None:
        # Même quand la télécommande est coupée
        allowed, is_loc = self.rc.is_authorized("127.0.0.1", None)
        self.assertTrue(allowed)
        self.assertTrue(is_loc)

        allowed_v6, is_loc_v6 = self.rc.is_authorized("::1", None)
        self.assertTrue(allowed_v6)
        self.assertTrue(is_loc_v6)


if __name__ == "__main__":
    unittest.main()
