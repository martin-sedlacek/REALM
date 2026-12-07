# Bimanual source provenance

Imported from the local `isaaclab_biman_sim` checkout at
`b62eec19eff8f102b0d44c18d5dd30375d1e61db`.

Robot USDs, URDFs, meshes, calibration files, small local assets and the dependency manifest
are copied unchanged. Robot, room and HDRI sources and licenses are recorded in
`assets/MANIFEST.csv`; robot inputs are pinned in `assets/robots/g1/SOURCE.json` and, for
Unitree's official fixed-base G1 USD (2.3, extracted unchanged from the pinned
`unitree_sim_isaaclab_usds` archive), in `assets/robots/unitree/SOURCE.json`. Objects are the rows
of REALM's object list (`realm/config/objects/objects.yaml`: one row per source mesh, its source
and license on the row); their wrappers are built from the rows at scene build, none ship here.
The swappable gripper USDs in
`assets/robots/grippers/` are not imported: REALM builds them with `scripts/build_gripper_usds.py`,
and their sources and hashes are in `assets/robots/grippers/PROVENANCE`. External packs are fetched
separately; this directory does not grant additional rights to those assets.

Python functionality was relocated into REALM's existing packages. The duplicate openpi client
was replaced by `packages/openpi-client`. Scene and expert modules were split by responsibility;
policy buffering and artifact writers are shared. Historical campaign claims were removed from
the report generator.

Bimanual plans use REALM's single seeded generator before scene construction. Compared with the
source, V-SC candidate pools are fixed by slot, layouts normalize quaternions, and demonstration
jitter is sampled before simulation. The open-cabinet configuration reuses the existing cabinet
and open-lid expert. These are new 2.1 benchmark semantics; they do not add entries to DROID's
SimReady catalogue. The PhysX renderer also drops the obsolete `RaytracedLighting` override.

Isaac Lab APIs were inspected at tag `v3.0.0`, commit
`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`. Container-side verification remains owed as listed in
`wiki/Shared-Robots.md`.
