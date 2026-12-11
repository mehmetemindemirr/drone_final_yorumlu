"""tools/pad_recorder.py DUMAN TESTI (sahte rclpy/MAVROS, bkz. test_pad_lander.py). Zemin z=0.4: yer referansi
(ARM anindaki z) dogru calismazsa yukseklik 0.4 m sapar ve konum bozulur. Gercek ROS/Gazebo degildir."""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import test_pad_lander as H  # noqa: E402  (sahte dunya, sahte izleyici, sahte rclpy)
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("pad_recorder_node", ROOT / "tools" / "pad_recorder.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)


def record_flight(pad, extra_args=(), z0=0.4, armed_before_start=False, fly_speed=1.0):
    clock = H.FakeClock()
    world = H.World(clock, pad, z0=z0)
    out_json = Path(tempfile.mkdtemp()) / "kayit.json"
    args = pr.parse(["--out", str(out_json), "--pad-east", str(pad[0]), "--pad-north", str(pad[1]), *extra_args])
    stubs = H.make_stubs(world)
    import types
    sm = types.ModuleType("std_msgs"); smm = types.ModuleType("std_msgs.msg")
    smm.String = lambda data="": H.Obj(data=data)
    stubs.update({"std_msgs": sm, "std_msgs.msg": smm})
    watcher = H.FakeWatcher(world, clock)
    buf = io.StringIO()

    def spin(node):
        if armed_before_start:
            world.armed = True
        for _ in range(40):                                   # state/pose akmaya baslasin (yerde)
            world.step()
        if not armed_before_start:
            world.mode = "GUIDED"
            world.apply("arm", H.Obj(value=True))
            world.apply("takeoff", H.Obj(altitude=5.0))
            for _ in range(500):                              # 25 sn: 5 m'ye cik
                world.step()
        else:
            world.z = z0 + 5.0
            world.mode = "GUIDED"
        ty = 0.0
        for _ in range(500):                                  # kuzeye yavas ucus (pad'in ustunden gecer)
            ty += fly_speed * 0.05
            world.target = (0.0, ty, z0 + 5.0)
            world.step()

    stubs["rclpy"].spin = spin
    with mock.patch.dict(sys.modules, stubs), mock.patch.object(pr, "time", clock), \
            mock.patch.object(pr, "build_watcher", lambda a, log=None: watcher), \
            mock.patch.object(pr, "subscribe_image", lambda *a, **k: None), \
            contextlib.redirect_stdout(buf):
        pr.run(args)
    return buf.getvalue(), out_json


class RecorderSmokeTests(unittest.TestCase):
    def test_gercek_zemin_ofsetiyle_dogru_konum(self):
        pad = (2.0, 9.0)                                      # yolun 2 m yaninda (yukseklik hatasi gorunsun)
        out, p = record_flight(pad)
        self.assertIn("Yer referansi (ARM): z=0.40", out)
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(len(data), 1, out[-1500:])
        r = data[0]
        self.assertTrue(r["recorded"], out[-1500:])
        self.assertLess(math.hypot(r["east_m"] - pad[0], r["north_m"] - pad[1]), 0.3, out[-1500:])
        self.assertIsNotNone(r["lat_deg"])                    # GPS ile enlem-boylam da uretildi
        self.assertIn("OZET", out)

    def test_ground_z_yanlis_verilirse_konum_bozulur(self):
        # referansin neden gerekli oldugunu kanitlar: sabit 0 verilince (gercek zemin 0.4) hata buyur
        pad = (2.0, 9.0)
        out_ok, p_ok = record_flight(pad)
        out_bad, p_bad = record_flight(pad, extra_args=("--ground-z", "-3.0"))
        err = lambda p: (lambda r: math.hypot(r["east_m"] - pad[0], r["north_m"] - pad[1]))(
            json.loads(p.read_text(encoding="utf-8"))[0])
        self.assertLess(err(p_ok), 0.3)
        self.assertGreater(err(p_bad), 1.0)

    def test_ucus_sirasinda_baslatilirsa_uyarir(self):
        out, _ = record_flight((0.0, 9.0), armed_before_start=True)
        self.assertIn("arm'dan SONRA baslatildi", out)


if __name__ == "__main__":
    unittest.main()
