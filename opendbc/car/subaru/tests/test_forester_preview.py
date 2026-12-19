import math
import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, CanData, gen_empty_fingerprint, structs
from opendbc.car.subaru.carcontroller import CarController
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, DBC


class Fixture:
  """Exercise the real Subaru parsers and car interface with in-memory messages."""

  def __init__(self):
    self.t = 1_000_000_000
    model = CAR.SUBARU_FORESTER_2022
    self.ci = CarInterface(CarInterface.get_non_essential_params(model))
    self.packer = CANPacker(DBC[model][Bus.pt])
    self.ci.update([])
    self.cc = structs.CarControl(enabled=True, latActive=True)

  @property
  def preview(self):
    controller = self.ci.CC
    assert isinstance(controller, CarController) and controller.forester_preview is not None
    return controller.forester_preview

  def update(self, *, cruise=False, resume=False, set_button=False, cancel=False, main=True, speed=23., angle=0., target=0.,
             stock=False, brake=False, gas=False, torque=0, aeb=False, fcw=False, eps=False, temp=False, acc=False,
             gear=121, open_door=False, seatbelt=False, nonadaptive=False, delta_ns=10_000_000, drop=None, corrupt=None):
    self.t += delta_ns
    signals = {
      "ES_Status": {"Cruise_Activated": cruise, "Cruise_Fault": acc},
      "ES_DashStatus": {"Cruise_On": main, "Conventional_Cruise": nonadaptive},
      "ES_Distance": {"Cruise_Resume": resume, "Cruise_Set": set_button, "Cruise_Cancel": cancel},
      "ES_Brake": {"Cruise_Activated": cruise, "AEB_Status": 8 if aeb else 0, "Brake_Pressure": 1 if aeb else 0},
      "ES_LKAS_State": {"LKAS_Alert": 2 if fcw else 0},
      "ES_LKAS_ANGLE": {"LKAS_Request": stock, "SET_3": 3},
      "Wheel_Speeds": dict.fromkeys(("FL", "FR", "RL", "RR"), speed * 3.6),
      "Steering_Torque": {"Steer_Torque_Sensor": torque, "Steer_Error_1": eps, "Steer_Warning": temp},
      "Steering_2": {"Steering_Angle": angle},
      "Brake_Status": {"Brake": brake}, "Throttle": {"Throttle_Pedal": 10 if gas else 0},
      "Transmission": {"Gear": gear}, "BodyInfo": {"DOOR_OPEN_FR": open_door},
      "Dashlights": {"SEATBELT_FL": seatbelt},
    }
    messages = []
    for parser in self.ci.can_parsers.values():
      for addr in sorted(parser.addresses):
        name = parser.dbc.addr_to_msg[addr].name
        if name == drop:
          continue
        address, data, bus = self.packer.make_can_msg(addr, parser.bus, signals.get(name, {}))
        if name == corrupt:
          data = bytes([data[0] ^ 1]) + data[1:]
        messages.append(CanData(address, data, bus))
    self.messages = messages
    self.ci.update([(self.t, messages)])
    self.cc.actuators.steeringAngleDeg = target
    return self.apply()

  def apply(self):
    result, frames = self.ci.apply(self.cc.as_reader(), self.t)
    assert not frames
    assert result.to_dict() == structs.CarControl.Actuators().to_dict()
    return self.preview.angle

  def start(self, angle=0., speed=23., use_set=False):
    for _ in range(4):
      initial = self.update(angle=angle, speed=speed)
      assert initial is None
    self.update(angle=angle, speed=speed, resume=not use_set, set_button=use_set)
    first = self.update(cruise=True, angle=angle, speed=speed, target=-10.)
    assert first == angle


class TestForesterPreview(unittest.TestCase):
  def test_no_transmit_path(self):
    for release in (False, True):
      for alpha in (False, True):
        params = CarInterface.get_params(CAR.SUBARU_FORESTER_2022, gen_empty_fingerprint(), [], alpha, release, False)
        self.assertTrue(params.dashcamOnly)
        self.assertFalse(params.openpilotLongitudinalControl)
        self.assertEqual(len(params.safetyConfigs), 1)
        self.assertEqual(params.safetyConfigs[0].safetyModel, structs.CarParams.SafetyModel.noOutput)
        self.assertEqual(params.safetyConfigs[0].safetyParam, 0)
        ci = CarInterface(params)
        cc = structs.CarControl(enabled=True, latActive=True, longActive=True)
        cc.cruiseControl.cancel = True
        cc.actuators.torque = 1.
        cc.actuators.accel = 1.
        for i in range(25):
          output, messages = ci.apply(cc.as_reader(), i * 10_000_000)
          self.assertEqual(messages, [])
          self.assertEqual(output.to_dict(), structs.CarControl.Actuators().to_dict())

  def test_no_enable_from_high_startup_or_held_button(self):
    for held in (True, False):
      f = Fixture()
      for _ in range(30):
        self.assertIsNone(f.update(cruise=True, resume=held))
      self.assertIsNone(f.update(resume=held))
      self.assertIsNone(f.update(cruise=True, resume=held))

  def test_expired_intent(self):
    f = Fixture()
    for _ in range(3):
      f.update()
    f.update(set_button=True)
    for _ in range(16):
      f.update()
    self.assertIsNone(f.update(cruise=True))

  def test_inhibit_and_require_new_action(self):
    cases = [dict(cancel=True, set_button=True), dict(brake=True), dict(gas=True), dict(torque=81), dict(torque=-81),
             dict(main=False), dict(stock=True), dict(gear=3), dict(open_door=True), dict(seatbelt=True), dict(eps=True),
             dict(temp=True), dict(acc=True), dict(aeb=True), dict(fcw=True), dict(nonadaptive=True), dict(speed=0.),
             dict(speed=17.9), dict(speed=28.1), dict(angle=2.6), dict(target=math.nan), dict(target=math.inf),
             dict(delta_ns=0), dict(delta_ns=40_000_000)]
    for overrides in cases:
      with self.subTest(**overrides):
        f = Fixture()
        f.start()
        self.assertIsNone(f.update(cruise=True, **overrides))
        for _ in range(5):
          self.assertIsNone(f.update(cruise=True, resume=True))
        f.start(use_set=True)

  def test_reversed_can_clock_invalidates_the_recording(self):
    f = Fixture()
    f.start()
    self.assertIsNone(f.update(cruise=True, delta_ns=-1))
    self.assertTrue(f.preview.corrupt)
    for _ in range(4):
      f.update()
    self.assertIsNone(f.update(cruise=True, set_button=True))

  def test_external_control_drop(self):
    for field, value in [('latActive', False), ('enabled', False), ('longActive', True), ('cancel', True)]:
      with self.subTest(field=field):
        f = Fixture()
        f.start()
        setattr(f.cc.cruiseControl if field == 'cancel' else f.cc, field, value)
        self.assertIsNone(f.update(cruise=True))
        setattr(f.cc.cruiseControl if field == 'cancel' else f.cc, field, not value)
        self.assertIsNone(f.update(cruise=True))

  def test_missing_or_invalid_camera_and_vehicle_inputs(self):
    for name in ('Transmission', 'Dashlights', 'BodyInfo', 'Steering_2', 'Steering_Torque', 'Brake_Status', 'Throttle', 'Wheel_Speeds', 'ES_Status',
                 'ES_Distance', 'ES_Brake', 'ES_LKAS_ANGLE', 'ES_DashStatus', 'ES_LKAS_State'):
      for failure in ('drop', 'corrupt'):
        with self.subTest(name=name, failure=failure):
          f = Fixture()
          f.start()
          for _ in range(1 if failure == 'corrupt' else 31):
            f.update(cruise=True, **{failure: name})
          self.assertIsNone(f.preview.angle)
          self.assertIsNone(f.update(cruise=True))

  def test_repeated_counter_and_malformed_input(self):
    for fault in ('repeat', 'short', 'long', 'unknown'):
      with self.subTest(fault=fault):
        f = Fixture()
        f.start()
        a, data, bus = next(m for m in f.messages if m.address == 0x124)
        invalid = {'repeat': data, 'short': data[:7], 'long': data + bytes(4),
                   'unknown': f.packer.make_can_msg(a, bus, {"SET_3": 0})[1]}[fault]
        f.t += 10_000_000
        f.ci.update([(f.t, [CanData(a, invalid, bus)])])
        self.assertIsNone(f.apply())
        self.assertTrue(f.preview.corrupt)

  def test_main_bus_angle_traffic_blocks_the_whole_replay(self):
    f = Fixture()
    f.start()
    direct = f.packer.make_can_msg("ES_LKAS_ANGLE", 0, {"LKAS_Request": False})
    f.t += 10_000_000
    f.ci.update([(f.t, [direct])])
    self.assertIsNone(f.apply())
    self.assertEqual(f.preview.reason, "unisolated")
    f.update()
    self.assertIsNone(f.update(cruise=True, set_button=True))

  def test_cached_state_expires(self):
    f = Fixture()
    f.start()
    for _ in range(5):
      f.t += 10_000_000
      f.apply()
    self.assertIsNone(f.preview.angle)

  def test_hand_off_slew_limit_and_symmetry(self):
    for v in (18.1, 21., 25., 27.9):
      for sign in (-1, 1):
        with self.subTest(speed=v, direction=sign):
          f = Fixture()
          f.start(angle=sign * 1.23, speed=v)
          measured = f.preview.angle
          speed = f.ci.CS.out.vEgoRaw
          limit, delta = f.preview.limits(speed)
          for i in range(240):
            nxt = f.update(speed=v, angle=measured, cruise=True, target=sign * 9999.)
            self.assertIsNotNone(nxt)
            self.assertLessEqual(abs(nxt - measured), delta + 1e-6)
            if i % 2 == 0:
              self.assertEqual(nxt, measured)
            self.assertLessEqual(abs(nxt), limit)
            measured = nxt
          self.assertAlmostEqual(measured, sign * limit, delta=0.011)

  def test_speed_quantization_envelope(self):
    # Four integer wheel samples can yield quarter-steps. Check every reachable mean,
    # including speed 21 m/s rounding down to 20.995 m/s.
    p = Fixture().preview
    step = 0.057 / 3.6
    for count in range(math.ceil(18 * 4 / step), math.floor(28 * 4 / step) + 1):
      raw = count * step / 4
      peak, delta = p.limits(raw)
      upper = raw + step / 2
      gain = p.vm.calc_curvature(math.radians(1.), upper, 0.) * upper ** 2
      self.assertLessEqual(peak * gain, 2.)
      self.assertLessEqual(delta * gain / 0.02, 2.)
      self.assertGreater(delta, 0.)
      self.assertLessEqual(peak, 14.)

  def test_unresponsive_wheel_stops_preview(self):
    for sign in (-1, 1):
      f = Fixture()
      f.start()
      seen = []
      for _ in range(75):
        value = f.update(cruise=True, angle=0., target=sign * 7.)
        if value is None:
          break
        seen.append(abs(value))
      self.assertGreater(max(seen), 1.)
      self.assertLessEqual(max(seen), 2.)
      self.assertEqual(f.preview.reason, 'no response')
      self.assertIsNone(f.update(cruise=True, angle=sign * 2., target=sign * 2.))

  def test_sibling_models_unchanged(self):
    for car in (CAR.SUBARU_FORESTER, CAR.SUBARU_OUTBACK_2023, CAR.SUBARU_ASCENT_2023, CAR.SUBARU_CROSSTREK_HYBRID):
      cp = CarInterface.get_non_essential_params(car)
      self.assertEqual(cp.safetyConfigs[0].safetyModel, structs.CarParams.SafetyModel.subaru)
      controller = CarInterface(cp).CC
      assert isinstance(controller, CarController)
      self.assertIsNone(controller.forester_preview)
      self.assertEqual(cp.dashcamOnly, car != CAR.SUBARU_FORESTER)
