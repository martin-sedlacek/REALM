"""Daimon DM-DataClaw / DM-TacClaw handheld gripper: device model checks and real2sim analysis (host only).

    layout.py      the 114-D observation.state layout, the 9930 placeholder mask, session loading
    kinematics.py  the device spec (realm/config/robots/handheld/dm_dataclaw/), jaw kinematics,
                   vendor URDF/STL reading (path configurable, never committed), fisheye projection
    analysis.py    convention checks, motion envelopes, jaw map, start poses -> results JSON
    overlay.py     CAD pads projected into a recorded wrist frame (needs PyAV: uv run --with av)

See README.md for results and the staged GPU commands.
"""
