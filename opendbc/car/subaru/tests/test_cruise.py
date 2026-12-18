import unittest

from opendbc.can import CANPacker
from opendbc.car import Bus
from opendbc.car.subaru.carstate import CarState
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, DBC, CanBus


class TestForesterCruise(unittest.TestCase):
  def setUp(self):
    car = CAR.SUBARU_FORESTER_2022
    CP = CarInterface.get_non_essential_params(car)
    self.cs = CarState(CP)
    self.parsers = self.cs.get_can_parsers(CP)
    self.packer = CANPacker(DBC[car][Bus.pt])
    self.cs.update(self.parsers)  # register signals
    self.time_ns = 0

  def update(self, *, main, status, brake_active, dash_active=False, gas=False, fcw=False):
    self.time_ns += 50_000_000
    messages = [
      self.packer.make_can_msg("ES_Status", CanBus.camera, {"Cruise_Activated": status}),
      self.packer.make_can_msg("ES_Brake", CanBus.camera, {"Cruise_Activated": brake_active}),
      self.packer.make_can_msg("ES_DashStatus", CanBus.camera, {"Cruise_On": main, "Cruise_Activated_Dash": dash_active}),
      self.packer.make_can_msg("ES_LKAS_State", CanBus.camera, {"LKAS_Alert": 2 if fcw else 0}),
      self.packer.make_can_msg("Throttle", CanBus.main, {"Throttle_Pedal": 20 if gas else 0}),
    ]
    for parser in self.parsers.values():
      parser.update([(self.time_ns, messages)])
    return self.cs.update(self.parsers)

  def test_fcw_with_cruise_off(self):
    # 2023 Sport: ES_Brake.Cruise_Activated pulses twice and outlasts the warning.
    for brake_active, fcw in ((False, True), (True, True), (False, True), (True, True), (True, False), (False, False)):
      state = self.update(main=False, status=False, brake_active=brake_active, fcw=fcw)
      self.assertEqual(state.stockFcw, fcw)
      self.assertFalse(state.cruiseState.available)
      self.assertFalse(state.cruiseState.enabled)

  def test_override_and_disengagement(self):
    self.assertTrue(self.update(main=True, status=True, brake_active=True, dash_active=True).cruiseState.enabled)
    state = self.update(main=True, status=True, brake_active=True, gas=True)
    self.assertTrue(state.gasPressed)
    self.assertTrue(state.cruiseState.enabled)
    state = self.update(main=True, status=False, brake_active=True)
    self.assertTrue(state.cruiseState.available)
    self.assertFalse(state.cruiseState.enabled)
