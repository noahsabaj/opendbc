"""Passive 2022–24 Forester steering calculations for log replay. No CAN output."""
import math

from opendbc.car import structs
from opendbc.car.lateral import AngleSteeringLimitsVM, get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.subaru.subarucan import subaru_checksum
from opendbc.car.vehicle_model import VehicleModel


class ForesterAnglePreview:
  # Simulation assumptions, not calibrated EPS limits. Restrict the exercise to a subset
  # of the speeds seen during active EyeSight steering in the 2023 Sport recordings.
  STEER_STEP = 2
  ANGLE_LIMITS = AngleSteeringLimitsVM(14., MAX_LATERAL_ACCEL=2., MAX_LATERAL_JERK=2.)
  MIN_SPEED = 18.
  MAX_SPEED = 28.
  MAX_TRACKING_ERROR = 2.5
  MAX_LEAD = 2.0
  PROGRESS_NS = 500_000_000
  MAX_INTERVAL_NS = 35_000_000
  INTENT_NS = 150_000_000

  # Maximum sample ages for the synthetic exercise, in milliseconds. Keys are (bus, address).
  INPUTS = {
    (0, 0x40): 40, (0, 0x48): 150, (0, 0x119): 60, (0, 0x11a): 60, (0, 0x13a): 60, (0, 0x13c): 60,
    (0, 0x390): 300, (0, 0x3ac): 300,
    (2, 0x124): 60, (2, 0x220): 150, (2, 0x221): 150, (2, 0x222): 150, (2, 0x321): 300, (2, 0x322): 300,
  }

  def __init__(self, CP):
    self.seen: dict[tuple[int, int], tuple[int, int]] = {}
    self.corrupt = False
    self.mirrored = False
    self.vm = VehicleModel(CP)
    # Conservative simulation envelope shared with the host check. Do not change the vehicle's tune.
    self.vm.update_params(1., 13.)
    self.prev_cruise: bool | None = None
    self.prev_button: bool | None = None
    self.intent_ns: int | None = None
    self.prev_ns: int | None = None
    self.angle: float | None = None
    self.reason = 'startup'
    self.last_step_ns = 0
    self.progress: tuple[int, float, int] | None = None

  def observe(self, packets):
    # The regular parser tolerates some missing counters. Reject even one corrupt input
    # for this numerical exercise and require a fresh recording before trying again.
    if packets and not isinstance(packets[0], list | tuple):
      packets = [packets]
    for timestamp, messages in packets:
      for addr, data, bus in messages:
        if bus == 0 and addr == 0x124:
          self.mirrored = True
        key = (bus, addr)
        if key not in self.INPUTS:
          continue
        if len(data) != 8 or subaru_checksum(addr, None, bytearray(data)) != data[0]:
          self.corrupt = True
          continue
        counter = data[1] & 15
        if key in self.seen:
          last_time, last_counter = self.seen[key]
          if timestamp < last_time or counter != (last_counter + 1) % 16:
            self.corrupt = True
        if addr == 0x124 and (data[7] >> 4) not in (2, 3):
          self.corrupt = True
        self.seen[key] = (timestamp, counter)

  def _fresh(self, now_ns: int) -> bool:
    return not self.corrupt and len(self.seen) == len(self.INPUTS) and all(
      0 <= now_ns - timestamp <= self.INPUTS[key] * 1_000_000 for key, (timestamp, _) in self.seen.items())

  def limits(self, speed: float) -> tuple[float, float]:
    # Each wheel reports 0.057 km/h increments. Use the upper edge of the rounding
    # interval plus a small margin for the float32 speed stored in CarState.
    upper = speed + 0.057 / (2 * 3.6) + 1e-5
    peak = min(self.ANGLE_LIMITS.STEER_ANGLE_MAX, get_max_angle_vm(upper, self.vm, self))
    delta = get_max_angle_delta_vm(upper, self.vm, self)
    return math.floor(100 * peak) / 100, math.floor(100 * delta) / 100

  def _stop(self, reason: str):
    self.angle = None
    self.reason = reason
    self.intent_ns = None
    self.last_step_ns = 0
    self.progress = None

  def update(self, CC, CS, now_ns: int):
    """Evaluate a hypothetical angle. A stopped preview needs a new explicit cruise action."""
    s = CS.out
    previous = self.prev_ns
    self.prev_ns = now_ns
    if (previous is None or not (0 < now_ns - previous <= self.MAX_INTERVAL_NS) or not s.canValid or
        s.canTimeout or not self._fresh(now_ns)):
      self.prev_cruise = self.prev_button = None
      self._stop("input")
      return

    d = CS.es_distance_msg
    enable_button = bool(d["Cruise_Set"] or d["Cruise_Resume"])
    rising = self.prev_cruise is False and s.cruiseState.enabled
    if self.prev_button is False and enable_button and self.prev_cruise is False:
      self.intent_ns = now_ns
    self.prev_button = enable_button
    self.prev_cruise = s.cruiseState.enabled
    if self.intent_ns is not None and now_ns - self.intent_ns > self.INTENT_NS:
      self.intent_ns = None

    angle, speed, target = s.steeringAngleDeg, s.vEgoRaw, CC.actuators.steeringAngleDeg
    if CC.cruiseControl.cancel or d["Cruise_Cancel"]:
      self._stop("cancel")
    elif self.mirrored:
      self._stop("unisolated")
    elif s.brakePressed or s.gasPressed or s.steeringPressed:
      self._stop("driver")
    elif s.stockLkas or s.stockAeb or s.stockFcw:
      self._stop("eyesight")
    elif (s.steerFaultPermanent or s.steerFaultTemporary or s.accFaulted or s.vehicleSensorsInvalid or s.carNotReady or
          CS.es_status_msg["Cruise_Fault"] or CS.es_brake_msg["Cruise_Brake_Fault"] or d["Cruise_Soft_Disable"]):
      self._stop("fault")
    elif (not s.cruiseState.available or s.cruiseState.nonAdaptive or s.cruiseState.standstill or s.standstill or s.doorOpen or
          s.seatbeltUnlatched or s.parkingBrake or s.gearShifter != structs.CarState.GearShifter.drive or CC.longActive):
      self._stop("state")
    elif not (self.MIN_SPEED <= speed <= self.MAX_SPEED and math.isfinite(angle) and math.isfinite(target)):
      self._stop("range")
    elif not s.cruiseState.enabled:
      # A SET/RESUME edge can precede ES_Status by one or two messages.
      self.angle = None
      self.progress = None
      self.reason = 'waiting'
    elif not (CC.enabled and CC.latActive) or s.blockPcmEnable:
      self._stop("disabled")
    elif rising and self.intent_ns is not None:
      self.intent_ns = None
      self.angle = round(angle, 2)
      self.last_step_ns = now_ns
      self.reason = 'tracking'
    elif self.angle is None:
      self._stop("no fresh action")

    if self.angle is None:
      return

    # Start at the measured angle. Check inhibitions every 10 ms, slew at 50 Hz.
    peak, delta = self.limits(speed)
    if abs(self.angle) > peak or abs(angle - self.angle) > self.MAX_TRACKING_ERROR:
      self._stop("tracking error")
      return
    # A small persistent error can hide a non-responding steering plant even below the hard bound.
    error = self.angle - angle
    direction = 1 if error > 0 else -1
    if abs(error) < 0.5:
      self.progress = None
    elif self.progress is None or self.progress[2] != direction:
      self.progress = (now_ns, angle, direction)
    elif now_ns - self.progress[0] >= self.PROGRESS_NS:
      if direction * (angle - self.progress[1]) < 0.1:
        self._stop("no response")
        return
      self.progress = (now_ns, angle, direction)

    if now_ns - self.last_step_ns >= 20_000_000:
      # Reduce the target, never relax the per-step bound to catch up with a delayed wheel.
      target = min(max(target, angle - self.MAX_LEAD), angle + self.MAX_LEAD)
      clipped = min(max(target, -peak), peak)
      candidate = round(min(max(clipped, self.angle - delta), self.angle + delta), 2)
      if abs(candidate - angle) > self.MAX_TRACKING_ERROR:
        self._stop("tracking error")
        return
      self.angle = candidate
      self.last_step_ns = now_ns
