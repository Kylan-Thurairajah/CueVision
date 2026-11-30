"""Deterministic, bounded ball motion for a single center-ball strike."""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt

Point = tuple[float, float]

_CAPTURE, _CONTACT, _CUSHION_X, _CUSHION_Y, _NO_EVENT = range(5)
_ZERO = (0.0, 0.0)
_EPSILON = 1e-9
_NO_HIT = float("inf")
_MAX_BALLS = 16
_MAX_STEPS = 2400
_MAX_EVENTS_PER_STEP = 24
_MAX_PATH_SEGMENTS = 96
_MAX_EVENT_WAYPOINTS = 32


@dataclass(frozen=True)
class TableProfile:
    width: float
    height: float
    radius: float
    pockets: tuple[Point, ...]
    pocket_radius: float
    rolling_deceleration: float = 180.0
    cushion_restitution: float = 0.82
    ball_restitution: float = 0.94

    def __post_init__(self):
        values = (
            self.width, self.height, self.radius, self.pocket_radius,
            self.rolling_deceleration, self.cushion_restitution, self.ball_restitution,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("Table dimensions and coefficients must be finite.")
        if self.radius <= 0 or min(self.width, self.height) <= 2 * self.radius:
            raise ValueError("Table bounds must accommodate a positive ball radius.")
        if self.pocket_radius <= 0 or len(self.pockets) > _MAX_BALLS:
            raise ValueError("Pocket calibration has an invalid radius or pocket count.")
        for x, y in self.pockets:
            if not (0 <= x <= self.width and 0 <= y <= self.height):
                raise ValueError("Pocket centers must be inside the table bounds.")
        if self.rolling_deceleration < 0 or not (
            0 <= self.cushion_restitution <= 1 and 0 <= self.ball_restitution <= 1
        ):
            raise ValueError("Rolling deceleration and restitution must be dissipative.")


@dataclass(frozen=True)
class Simulation:
    paths: tuple[tuple[Point, ...], ...]
    pocketed: tuple[tuple[int, int], ...]
    contacts: tuple[tuple[int, int], ...]
    settled: bool
    final_velocities: tuple[Point, ...]
    steps: int


def _entry_time(dx, dy, vx, vy, radius_squared):
    """First inward crossing of a circle with constant relative velocity."""
    gap = dx * dx + dy * dy - radius_squared
    approach = dx * vx + dy * vy
    if approach >= 0:
        return _NO_HIT
    if gap <= 0:
        return 0.0
    discriminant = approach * approach - (vx * vx + vy * vy) * gap
    if discriminant <= 0:
        return _NO_HIT
    # This form of the quadratic root avoids cancellation near contact.
    return gap / (-approach + sqrt(discriminant))


def _next_event(profile, positions, velocities, active, moving, horizon):
    event = (horizon, _NO_EVENT, 0, 0)
    radius = profile.radius
    pocket_radius_squared = profile.pocket_radius ** 2
    contact_radius_squared = (2 * radius) ** 2
    moving_set = set(moving)
    for index in moving:
        x, y = positions[index]
        vx, vy = velocities[index]

        if vx != 0:
            boundary = profile.width - radius if vx > 0 else radius
            event = min(event, (max(0.0, (boundary - x) / vx), _CUSHION_X, index, 0))
        if vy != 0:
            boundary = profile.height - radius if vy > 0 else radius
            event = min(event, (max(0.0, (boundary - y) / vy), _CUSHION_Y, index, 0))

        for pocket, (px, py) in enumerate(profile.pockets):
            dx, dy = x - px, y - py
            if dx * dx + dy * dy <= pocket_radius_squared:
                hit = 0.0
            else:
                hit = _entry_time(dx, dy, vx, vy, pocket_radius_squared)
            event = min(event, (hit, _CAPTURE, index, pocket))

        for other in active:
            if other == index or (other < index and other in moving_set):
                continue
            ox, oy = positions[other]
            ovx, ovy = velocities[other]
            hit = _entry_time(x - ox, y - oy, vx - ovx, vy - ovy, contact_radius_squared)
            i, j = (index, other) if index < other else (other, index)
            event = min(event, (hit, _CONTACT, i, j))
    return event


def _advance(positions, velocities, moving, seconds, deceleration):
    for index in moving:
        x, y = positions[index]
        vx, vy = velocities[index]
        positions[index] = (x + vx * seconds, y + vy * seconds)
        if deceleration:
            speed = hypot(vx, vy)
            retained = max(0.0, 1 - deceleration * seconds / speed)
            velocities[index] = (vx * retained, vy * retained)


def _resolve_contact(positions, velocities, index, other, restitution):
    x, y = positions[index]
    ox, oy = positions[other]
    dx, dy = ox - x, oy - y
    distance = hypot(dx, dy)
    nx, ny = dx / distance, dy / distance
    vx, vy = velocities[index]
    ovx, ovy = velocities[other]
    closing_speed = (vx - ovx) * nx + (vy - ovy) * ny
    if closing_speed <= 0:
        return False
    impulse = (1 + restitution) * closing_speed / 2
    velocities[index] = (vx - impulse * nx, vy - impulse * ny)
    velocities[other] = (ovx + impulse * nx, ovy + impulse * ny)
    return True


def _append_position(path, position):
    if position != path[-1]:
        path.append(position)


def simulate_shot(profile, centers, cue_index, velocity, *, max_steps=600, dt=1 / 120):
    """Roll out a cue strike in table units, stopping on rest or a work limit.

    Swept contacts are resolved inside each fixed step. Rolling friction
    reduces speed after each traversed segment. Paths retain the initial and
    final centers and sample intermediate movement at a bounded cadence.
    """
    if not isinstance(max_steps, int) or not 0 <= max_steps <= _MAX_STEPS:
        raise ValueError(f"max_steps must be between 0 and {_MAX_STEPS}.")
    if not isfinite(dt) or dt <= 0:
        raise ValueError("The time step must be positive and finite.")
    positions = [(float(x), float(y)) for x, y in centers]
    if not 1 <= len(positions) <= _MAX_BALLS or not 0 <= cue_index < len(positions):
        raise ValueError("Provide up to 16 balls and a valid cue-ball index.")
    radius = profile.radius
    for index, (x, y) in enumerate(positions):
        if not (radius <= x <= profile.width - radius and radius <= y <= profile.height - radius):
            raise ValueError("A ball center is outside the playable bounds.")
        if any(hypot(x - ox, y - oy) < 2 * radius * (1 - _EPSILON) for ox, oy in positions[:index]):
            raise ValueError("Starting ball positions overlap.")
    vx, vy = map(float, velocity)
    if not isfinite(vx) or not isfinite(vy):
        raise ValueError("Cue velocity must be finite.")

    velocities = [_ZERO] * len(positions)
    velocities[cue_index] = (vx, vy)
    active = list(range(len(positions)))
    paths = [[position] for position in positions]
    event_waypoints = [0] * len(positions)
    pocketed = []
    contacts = []
    stride = max(1, (max_steps + _MAX_PATH_SEGMENTS - 1) // _MAX_PATH_SEGMENTS)
    limited = False
    steps = 0

    while steps < max_steps and any(velocities[index] != _ZERO for index in active):
        remaining = dt
        events = 0
        while remaining > 0:
            moving = [index for index in active if velocities[index] != _ZERO]
            if not moving:
                break
            when, kind, index, other = _next_event(profile, positions, velocities, active, moving, remaining)
            elapsed = when
            _advance(positions, velocities, moving, elapsed, profile.rolling_deceleration)
            remaining -= elapsed
            if kind == _NO_EVENT:
                break

            if kind == _CAPTURE:
                active.remove(index)
                velocities[index] = _ZERO
                pocketed.append((index, other))
            elif kind == _CONTACT:
                if _resolve_contact(positions, velocities, index, other, profile.ball_restitution):
                    contacts.append((index, other))
                if event_waypoints[other] < _MAX_EVENT_WAYPOINTS:
                    _append_position(paths[other], positions[other])
                    event_waypoints[other] += 1
            else:
                x, y = positions[index]
                vx, vy = velocities[index]
                if kind == _CUSHION_X:
                    positions[index] = (min(max(x, radius), profile.width - radius), y)
                    velocities[index] = (-vx * profile.cushion_restitution, vy)
                else:
                    positions[index] = (x, min(max(y, radius), profile.height - radius))
                    velocities[index] = (vx, -vy * profile.cushion_restitution)

            if event_waypoints[index] < _MAX_EVENT_WAYPOINTS:
                _append_position(paths[index], positions[index])
                event_waypoints[index] += 1
            events += 1
            if events == _MAX_EVENTS_PER_STEP and remaining > 0:
                limited = True
                break
        steps += 1
        if steps % stride == 0:
            for path, position in zip(paths, positions):
                _append_position(path, position)
        if limited:
            break

    for path, position in zip(paths, positions):
        _append_position(path, position)
    return Simulation(
        paths=tuple(map(tuple, paths)),
        pocketed=tuple(pocketed),
        contacts=tuple(contacts),
        settled=not limited and all(velocities[index] == _ZERO for index in active),
        final_velocities=tuple(velocities),
        steps=steps,
    )
