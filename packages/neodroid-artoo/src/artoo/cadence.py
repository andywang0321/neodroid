"""The station's pacing modes: the fixed clock grid (default) or client-paced.

Clock mode is contract §7: the session owns the cadence, applies an early action
at the next grid boundary, and reports ``late_action``. Client mode is additive:
the station applies on arrival and answers immediately, and the client owns the
period (the next-session replay/loop). The API version and the default stay
unchanged.
"""

CADENCE_CLOCK = "clock"
CADENCE_CLIENT = "client"
CADENCES = (CADENCE_CLOCK, CADENCE_CLIENT)
