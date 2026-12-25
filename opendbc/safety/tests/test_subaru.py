#!/usr/bin/env python3
import enum
import unittest
from functools import partial
import numpy as np

from opendbc.car.lateral import AngleSteeringLimitsVM, get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.structs import CarParams
from opendbc.car.subaru.interface import CarInterface
from opendbc.car.subaru.values import CAR, SubaruSafetyFlags
from opendbc.car.vehicle_model import VehicleModel
import opendbc.safety.tests.common as common
from opendbc.safety.tests.common import away_round


class SubaruMsg(enum.IntEnum):
  Brake_Status      = 0x13c
  CruiseControl     = 0x240
  Throttle          = 0x40
  Steering_Torque   = 0x119
  Steering_2        = 0x11a
  Wheel_Speeds      = 0x13a
  ES_LKAS           = 0x122
  ES_LKAS_ANGLE     = 0x124
  ES_Distance       = 0x221
  ES_Status         = 0x222
  ES_DashStatus     = 0x321
  ES_LKAS_State     = 0x322
  ES_Infotainment   = 0x323


SUBARU_MAIN_BUS = 0
SUBARU_ALT_BUS  = 1
SUBARU_CAM_BUS  = 2


def lkas_tx_msgs(alt_bus):
  return [[SubaruMsg.ES_LKAS,           SUBARU_MAIN_BUS],
          [SubaruMsg.ES_Distance,       alt_bus],
          [SubaruMsg.ES_DashStatus,     SUBARU_MAIN_BUS],
          [SubaruMsg.ES_LKAS_State,     SUBARU_MAIN_BUS],
          [SubaruMsg.ES_Infotainment,   SUBARU_MAIN_BUS]]


def fwd_blacklisted_addr():
  return {SUBARU_CAM_BUS: [SubaruMsg.ES_LKAS, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State, SubaruMsg.ES_Infotainment]}


class TestSubaruSafetyBase(common.CarSafetyTest):
  DBC = "subaru_global_2017_generated"
  SAFETY_MODEL = CarParams.SafetyModel.subaru

  RELAY_MALFUNCTION_ADDRS = {SUBARU_MAIN_BUS: (SubaruMsg.ES_LKAS, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State,
                                               SubaruMsg.ES_Infotainment)}
  FWD_BLACKLISTED_ADDRS = fwd_blacklisted_addr()

  MAX_RT_DELTA = 940

  DRIVER_TORQUE_ALLOWANCE = 60
  DRIVER_TORQUE_FACTOR = 50

  ALT_MAIN_BUS = SUBARU_MAIN_BUS

  INACTIVE_GAS = 1818

  def _torque_driver_msg(self, torque):
    values = {"Steer_Torque_Sensor": torque}
    return self.packer.make_can_msg_safety("Steering_Torque", 0, values)

  def _speed_msg(self, speed):
    values = {s: speed for s in ["FR", "FL", "RR", "RL"]}
    return self.packer.make_can_msg_safety("Wheel_Speeds", self.ALT_MAIN_BUS, values)

  def _user_brake_msg(self, brake):
    values = {"Brake": brake}
    return self.packer.make_can_msg_safety("Brake_Status", self.ALT_MAIN_BUS, values)

  def _user_gas_msg(self, gas):
    values = {"Throttle_Pedal": gas}
    return self.packer.make_can_msg_safety("Throttle", 0, values)

  def _pcm_status_msg(self, enable):
    values = {"Cruise_Activated": enable}
    return self.packer.make_can_msg_safety("CruiseControl", self.ALT_MAIN_BUS, values)


class TestSubaruStockLongitudinalSafetyBase(TestSubaruSafetyBase):
  def _cancel_msg(self, cancel, cruise_throttle=0):
    values = {"Cruise_Cancel": cancel, "Cruise_Throttle": cruise_throttle}
    return self.packer.make_can_msg_safety("ES_Distance", self.ALT_MAIN_BUS, values)

  def test_cancel_message(self):
    # test that we can only send the cancel message (ES_Distance) with inactive throttle (1818) and Cruise_Cancel=1
    for cancel in [True, False]:
      self._generic_limit_safety_check(partial(self._cancel_msg, cancel), self.INACTIVE_GAS, self.INACTIVE_GAS, 0, 2**12, 1, self.INACTIVE_GAS, cancel)


class TestSubaruTorqueSafetyBase(TestSubaruSafetyBase, common.DriverTorqueSteeringSafetyTest, common.SteerRequestCutSafetyTest):
  MAX_RATE_UP = 50
  MAX_RATE_DOWN = 70
  MAX_TORQUE_LOOKUP = [0], [2047]

  # Safety around steering req bit
  MIN_VALID_STEERING_FRAMES = 7
  MAX_INVALID_STEERING_FRAMES = 1
  STEER_STEP = 2

  def _torque_cmd_msg(self, torque, steer_req=1):
    values = {"LKAS_Output": torque, "LKAS_Request": steer_req}
    return self.packer.make_can_msg_safety("ES_LKAS", SUBARU_MAIN_BUS, values)


class TestSubaruGen1TorqueStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, TestSubaruTorqueSafetyBase):
  TX_MSGS = lkas_tx_msgs(SUBARU_MAIN_BUS)


class TestSubaruGen2TorqueSafetyBase(TestSubaruTorqueSafetyBase):
  ALT_MAIN_BUS = SUBARU_ALT_BUS

  MAX_RATE_UP = 40
  MAX_RATE_DOWN = 40
  MAX_TORQUE_LOOKUP = [0], [1000]


class TestSubaruGen2TorqueStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, TestSubaruGen2TorqueSafetyBase):
  SAFETY_PARAM = SubaruSafetyFlags.GEN2

  TX_MSGS = lkas_tx_msgs(SUBARU_ALT_BUS)


class _ForesterAngleLimits:
  STEER_STEP = 2
  ANGLE_LIMITS = AngleSteeringLimitsVM(190)  # deg


class TestSubaruGen1AngleStockLongitudinalSafety(TestSubaruStockLongitudinalSafetyBase, common.AngleSteeringSafetyTest):
  """Research-only angle-steering safety prototype tests; runtime SUBARU_FORESTER_2022 stays dashcamOnly."""
  SAFETY_PARAM = SubaruSafetyFlags.ANGLE
  TX_MSGS = [
    [SubaruMsg.ES_LKAS_ANGLE,   SUBARU_MAIN_BUS],
    [SubaruMsg.ES_Distance,     SUBARU_MAIN_BUS],
    [SubaruMsg.ES_DashStatus,   SUBARU_MAIN_BUS],
    [SubaruMsg.ES_LKAS_State,   SUBARU_MAIN_BUS],
    [SubaruMsg.ES_Infotainment, SUBARU_MAIN_BUS],
  ]
  RELAY_MALFUNCTION_ADDRS = {SUBARU_MAIN_BUS: (SubaruMsg.ES_LKAS_ANGLE, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State,
                                               SubaruMsg.ES_Infotainment)}
  FWD_BLACKLISTED_ADDRS = {SUBARU_CAM_BUS: [SubaruMsg.ES_LKAS_ANGLE, SubaruMsg.ES_DashStatus, SubaruMsg.ES_LKAS_State, SubaruMsg.ES_Infotainment]}

  STEER_ANGLE_MAX = _ForesterAngleLimits.ANGLE_LIMITS.STEER_ANGLE_MAX
  DEG_TO_CAN = 100
  LATERAL_FREQUENCY = 50
  cnt_angle_cmd = 0

  def setUp(self):
    super().setUp()
    cp = CarInterface.get_non_essential_params(CAR.SUBARU_FORESTER_2022)
    self.VM = VehicleModel(cp)
    self.VM.update_params(1.0, 13.0)

  def _get_steer_cmd_angle_max(self, speed):
    return min(self.STEER_ANGLE_MAX, get_max_angle_vm(max(speed, 1), self.VM, _ForesterAngleLimits))

  def _speed_msg(self, speed):
    kph = speed * 3.6
    values = {s: kph for s in ["FR", "FL", "RR", "RL"]}
    return self.packer.make_can_msg_safety("Wheel_Speeds", self.ALT_MAIN_BUS, values)

  def _angle_meas_msg(self, angle: float):
    return self.packer.make_can_msg_safety("Steering_2", SUBARU_MAIN_BUS, {"Steering_Angle": angle})

  def _angle_cmd_msg(self, angle: float, enabled: bool, increment_timer: bool = True, set_3: int | None = None):
    if set_3 is None:
      set_3 = 3 if enabled else 2
    values = {"LKAS_Output": angle, "LKAS_Request": 1 if enabled else 0, "SET_3": set_3}
    if increment_timer:
      self.safety.set_timer(self.__class__.cnt_angle_cmd * int(1e6 / self.LATERAL_FREQUENCY))
      self.__class__.cnt_angle_cmd += 1
    return self.packer.make_can_msg_safety("ES_LKAS_ANGLE", SUBARU_MAIN_BUS, values)

  def _pcm_status_msg(self, enable):
    return self.packer.make_can_msg_safety("ES_Status", SUBARU_CAM_BUS, {"Cruise_Activated": enable})

  def test_angle_cmd_when_enabled(self):
    # Covered by ISO 11270 vehicle-model lateral accel and jerk sweeps below.
    pass

  def test_lateral_accel_limit(self):
    for speed in np.linspace(0, 40, 40):
      speed = max(speed, 1.0)
      sent = speed + 1.0
      sent_can = away_round(sent * 3.6 / 0.057) * 0.057 / 3.6
      speed = round(sent_can * 1000) / 1000 - 1.0
      for sign in (-1, 1):
        self.safety.set_controls_allowed(True)
        self._reset_speed_measurement(speed + 1.0)
        max_angle_float = get_max_angle_vm(speed, self.VM, _ForesterAngleLimits)
        max_angle_can = min(int(max_angle_float * self.DEG_TO_CAN + 1.0), self.STEER_ANGLE_MAX * self.DEG_TO_CAN)
        for over in (0, 1):
          self.safety.set_desired_angle_last(sign * max_angle_can)
          self.assertEqual(not over, self._tx(self._angle_cmd_msg(sign * (max_angle_can + over) / self.DEG_TO_CAN, True)))

  def test_max_angle(self):
    # At these speeds the lateral accel limit alone allows far more than the maximum angle
    for speed in (0.0, 1.0, 5.0):
      self._reset_speed_measurement(speed)
      for sign in (-1, 1):
        self._reset_angle_measurement(sign * 100.0)
        self.safety.set_controls_allowed(True)
        for angle, should_tx in ((self.STEER_ANGLE_MAX, True), (self.STEER_ANGLE_MAX + 0.01, False), (360.0, False), (600.0, False)):
          with self.subTest(speed=speed, angle=sign * angle):
            self._set_prev_desired_angle(sign * angle)
            self.assertEqual(should_tx, self._tx(self._angle_cmd_msg(sign * angle, True)))

        # a blocked command goes back to the measured angle, which is too far from the maximum for one step at 5 m/s
        if speed == 5.0:
          self.assertFalse(self._tx(self._angle_cmd_msg(sign * self.STEER_ANGLE_MAX, True)))
          self.assertTrue(self._tx(self._angle_cmd_msg(sign * 100.0, True)))

  def test_max_angle_when_inactive(self):
    # The driver can turn the wheel further than the maximum angle. Commands that don't steer stay at the maximum then.
    for controls_allowed in (False, True):
      self.safety.set_controls_allowed(controls_allowed)
      for sign in (-1, 1):
        self._reset_angle_measurement(sign * 474.0)
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * self.STEER_ANGLE_MAX, False)))
        self.assertFalse(self._tx(self._angle_cmd_msg(sign * 474.0, False)))

  def test_lateral_jerk_limit(self):
    for speed in np.linspace(1.05, 40, 40):
      sent = speed + 1.0
      for sign in (-1, 1):
        self.safety.set_controls_allowed(True)
        self._reset_speed_measurement(sent)
        sp = self.safety.get_vehicle_speed_min() - 1.0
        max_delta = get_max_angle_delta_vm(sp, self.VM, _ForesterAngleLimits)
        delta_can = int(max_delta * self.DEG_TO_CAN + 1.0)
        self._reset_angle_measurement(0.0)
        self._tx(self._angle_cmd_msg(0.0, True))
        self.assertTrue(self._tx(self._angle_cmd_msg(sign * delta_can / self.DEG_TO_CAN, True)))
        self.safety.set_desired_angle_last(0)
        self.assertFalse(self._tx(self._angle_cmd_msg(sign * (delta_can + 1) / self.DEG_TO_CAN, True)))

  def test_set_3_invariants(self):
    self._reset_speed_measurement(20.0)
    self._reset_angle_measurement(0.0)
    for req in (False, True):
      for set_3 in (0, 1, 2, 3):
        with self.subTest(req=req, set_3=set_3):
          self.safety.set_controls_allowed(req)
          self.safety.set_desired_angle_last(0)
          expected = (set_3 == 3) if req else (set_3 in (2, 3))
          self.assertEqual(expected, self._tx(self._angle_cmd_msg(0.0, req, set_3=set_3)))

  def test_set_3_violation_keeps_rate_limit(self):
    # Blocked commands must not walk the angle that the next command is rate limited against
    self._reset_speed_measurement(20.0)
    self._reset_angle_measurement(0.0)
    self.safety.set_controls_allowed(True)
    self._set_prev_desired_angle(0)
    step = get_max_angle_delta_vm(20.0, self.VM, _ForesterAngleLimits)
    for i in range(1, 11):
      self.assertFalse(self._tx(self._angle_cmd_msg(i * step, True, set_3=2)))
    self.assertFalse(self._tx(self._angle_cmd_msg(10 * step, True)))

  def test_ignores_cruise_control_msg_in_angle_mode(self):
    self.assertFalse(self.safety.get_controls_allowed())
    self._rx(self.packer.make_can_msg_safety("CruiseControl", SUBARU_MAIN_BUS, {"Cruise_Activated": True}))
    self.assertFalse(self.safety.get_controls_allowed())
    self._rx(self._pcm_status_msg(False))
    self._rx(self._pcm_status_msg(True))
    self.assertTrue(self.safety.get_controls_allowed())


class TestSubaruGen2FlagAngleStockLongitudinalSafety(TestSubaruGen1AngleStockLongitudinalSafety):
  SAFETY_PARAM = SubaruSafetyFlags.ANGLE | SubaruSafetyFlags.GEN2


if __name__ == "__main__":
  unittest.main()
