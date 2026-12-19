import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, DBC, CanBus


class TestForesterCruise(unittest.TestCase):
  def setUp(self):
    self.car = CAR.SUBARU_FORESTER_2022
    self.packer = CANPacker(DBC[self.car][Bus.pt])
    self.ci = CarInterface(CarInterface.get_non_essential_params(self.car))
    self.ci.update([])  # subscribe to CAN signals
    self.t = 0

  def sample(self, *, main=True, status=False, brake=False, dash=False, gas=False, warning=False, lkas=False):
    self.t += 50_000_000
    messages = [
      self.packer.make_can_msg("ES_DashStatus", CanBus.camera, {"Cruise_On": main, "Cruise_Activated_Dash": dash}),
      self.packer.make_can_msg("ES_Brake", CanBus.camera, {"Cruise_Activated": brake}),
      self.packer.make_can_msg("ES_Status", CanBus.camera, {"Cruise_Activated": status}),
      self.packer.make_can_msg("ES_LKAS_State", CanBus.camera, {"LKAS_Alert": 2 if warning else 0}),
      self.packer.make_can_msg("ES_LKAS_ANGLE", CanBus.camera, {"LKAS_Request": lkas, "LKAS_Output": -2.5, "SET_3": 2}),
      self.packer.make_can_msg("Throttle", CanBus.main, {"Throttle_Pedal": 20 if gas else 0}),
    ]
    supplied = {(addr, bus) for addr, _, bus in messages}
    for parser in self.ci.can_parsers.values():
      for addr in sorted(parser.addresses):
        if (addr, parser.bus) not in supplied:
          messages.append(self.packer.make_can_msg(addr, parser.bus, {}))
    cs = self.ci.update([(self.t, messages)])
    self.assertTrue(cs.canValid)
    return cs

  def test_brake_activity_does_not_engage_cruise(self):
    # 2023 Sport, commaCarSegments route 0000002d--178c6e6cb6 segment 12.
    # ES_Brake.Cruise_Activated pulses twice during a warning with cruise main off.
    for main in (False, True):
      for brake, warning in ((False, True), (True, True), (False, True), (True, True), (True, False), (False, False)):
        cs = self.sample(main=main, brake=brake, warning=warning)
        self.assertEqual(cs.stockFcw, warning)
        self.assertEqual(cs.cruiseState.available, main)
        self.assertFalse(cs.cruiseState.enabled)

  def test_accelerator_override_and_cancel(self):
    self.assertTrue(self.sample(status=True, brake=True, dash=True).cruiseState.enabled)
    self.assertTrue(self.sample(status=True, brake=True, gas=True).cruiseState.enabled)
    self.assertFalse(self.sample(brake=True, dash=True).cruiseState.enabled)

  def test_cruise_source_is_camera(self):
    self.sample()
    self.assertTrue(self.sample(status=True).cruiseState.enabled)
    self.sample()
    for bus in (CanBus.main, CanBus.alt):
      msg = self.packer.make_can_msg("ES_Status", bus, {"Cruise_Activated": 1})
      self.t += 50_000_000
      self.assertFalse(self.ci.update([(self.t, [msg])]).cruiseState.enabled)

  def test_stock_steering_is_independent_of_cruise(self):
    for cruise in (False, True):
      for request in (True, False):
        cs = self.sample(main=cruise, status=cruise, lkas=request)
        self.assertEqual(cs.stockLkas, request)
        self.assertEqual(cs.cruiseState.enabled, cruise)

  def test_no_steering_from_wrong_bus(self):
    self.sample()
    for bus in (CanBus.main, CanBus.alt):
      msg = self.packer.make_can_msg("ES_LKAS_ANGLE", bus, {"LKAS_Request": True})
      self.t += 20_000_000
      self.assertFalse(self.ci.update([(self.t, [msg])]).stockLkas)

  def test_still_passive(self):
    for release in (False, True):
      for alpha_long in (False, True):
        cp = CarInterface.get_params(self.car, gen_empty_fingerprint(), [], alpha_long, release, False)
        self.assertTrue(cp.dashcamOnly)
        self.assertFalse(cp.openpilotLongitudinalControl)
        self.assertFalse(cp.alphaLongitudinalAvailable)
