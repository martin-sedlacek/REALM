# R3.5 What a DROID policy receives (host half)

Gate R3.5 of the [release plan](../REALM-1.5-Release-Plan.md), ledger row in [REALM-1.5-Release](../REALM-1.5-Release.md).
Host only, no simulator; the tables below are generated:

```sh
uv run python -m tooling.policies.policy_inputs --out tmp/r15/policy_inputs.md   # the tables below this header
```

Method (`tooling/policies/policy_inputs.py`, asserted by `tests/test_policy_inputs.py`): a twin plan from the
planner, an `Observation` laid out as `Env.observe` lays it out (each view at its planned size, filled with one
constant value per view so the order is visible: external_0 10, external_1 20, wrist 30; the arm joints; the gripper
as the Robotiq definition's `gripper_fraction`; the EE pose), then the driver's own request path
(`rollout.DroidPolicy` -> `PolicyChunks` -> `InferenceClient` -> adapter) into a recording policy server installed
as the adapter's transport (openpi's websocket client with the vendored `image_tools`; the same under DreamZero's
session client). The debug adapter has no transport: its record is the request it is handed.

## Verdict

- **Images.** openpi gets one exterior view and the wrist, letterboxed to 224 x 224: `external_0`, except on the
  drawers with `--multi-view`, where it gets `external_1` (`rollout.wants_base_im_second`). DreamZero gets both
  exterior views and the wrist at 320 x 180 and refuses a run without `--multi-view`. The order is the
  configured one (external_0, external_1, wrist) on every adapter.
- **Cameras.** On all ten twins x Default and S-* (60 plans), every planned camera equals `cameras.yaml` (320 x 180,
  the 1280 x 720 field of view kept; external focal length 9.825 mm over a 20.955 mm aperture, fx 150.0 px; wrist
  2.8 / 5.376 mm, fx 166.7 px; clipping) and `camera_extrinsics.yaml` composed onto the arm base (the task's
  `cam1` / `cam2` keys); `--full-res` gives 1280 x 720. `camera_cfg` hands the renderer exactly those values
  (OpenGL convention, the wrist's pose refreshed per capture).
- **Proprioception.** The seven arm joints in rad, in order (openpi float64, DreamZero float32); the gripper as
  closure in [0, 1] (0 open, 1 closed: the Robotiq drive joint's fraction of its stroke), shape (1,); DreamZero's
  `cartesian_position` is [x, y, z, roll, pitch, yaw] in the arm-base frame, float32.
- **Instruction.** Every S-* setting's prompt reaches openpi and DreamZero byte-equal to the plan's instruction,
  different from Default's; each S-* setting draws three phrasings per task over 25 rollouts (table below).

GPU half (owed, R3.5 on the release image): read the delivered frames, intrinsics and camera poses back from the
renderer on both presets and compare with this page.

## What each adapter receives

First query of rollout 0, `put_green_block_into_bowl` Default and `open_drawer` Default (seed 1234), `--multi-view` on; images: (H, W, C) and the constant value of the view they came from (external_0 10, external_1 20, wrist 30).

### debug: put_green_block_into_bowl

| key | received |
|---|---|
| `instruction` | put the green block in the bowl |
| `base_im` | {'image': [180, 320, 3], 'value': 10, 'dtype': 'uint8'} |
| `base_im_second` | {'image': [180, 320, 3], 'value': 20, 'dtype': 'uint8'} |
| `wrist_im` | {'image': [180, 320, 3], 'value': 30, 'dtype': 'uint8'} |
| `robot_state` | {'shape': [7], 'dtype': 'float64', 'values': [0.1, -0.6, 0.05, -2.4, 0.02, 1.9, 0.3]} |
| `gripper_state` | 0.2546478970794687 |
| `use_base_im_second` | False |
| `ee_control` | False |
| `cartesian_position` | {'shape': [6], 'dtype': 'float32', 'values': [0.44999998807907104, -0.05000000074505806, 0.3361090123653412, 3.1415929794311523, 0.0, 0.0]} |

### openpi: put_green_block_into_bowl

| key | received |
|---|---|
| `prompt` | put the green block in the bowl |
| `observation/joint_position` | {'shape': [7], 'dtype': 'float64', 'values': [0.1, -0.6, 0.05, -2.4, 0.02, 1.9, 0.3]} |
| `observation/gripper_position` | {'shape': [1], 'dtype': 'float64', 'values': [0.254648]} |
| `observation/exterior_image_1_left` | {'image': [224, 224, 3], 'value': 10, 'dtype': 'uint8'} |
| `observation/wrist_image_left` | {'image': [224, 224, 3], 'value': 30, 'dtype': 'uint8'} |

### dreamzero: put_green_block_into_bowl

| key | received |
|---|---|
| `observation/exterior_image_0_left` | {'image': [180, 320, 3], 'value': 10, 'dtype': 'uint8'} |
| `observation/exterior_image_1_left` | {'image': [180, 320, 3], 'value': 20, 'dtype': 'uint8'} |
| `observation/wrist_image_left` | {'image': [180, 320, 3], 'value': 30, 'dtype': 'uint8'} |
| `observation/joint_position` | {'shape': [7], 'dtype': 'float32', 'values': [0.10000000149011612, -0.6000000238418579, 0.05000000074505806, -2.4000000953674316, 0.019999999552965164, 1.899999976158142, 0.30000001192092896]} |
| `observation/cartesian_position` | {'shape': [6], 'dtype': 'float32', 'values': [0.44999998807907104, -0.05000000074505806, 0.3361090123653412, 3.1415929794311523, 0.0, 0.0]} |
| `observation/gripper_position` | {'shape': [1], 'dtype': 'float32', 'values': [0.25464800000190735]} |
| `prompt` | put the green block in the bowl |
| `session_id` | a uuid4, renewed on reset |
| `endpoint` | infer |

### debug: open_drawer

| key | received |
|---|---|
| `instruction` | open the top drawer |
| `base_im` | {'image': [180, 320, 3], 'value': 10, 'dtype': 'uint8'} |
| `base_im_second` | {'image': [180, 320, 3], 'value': 20, 'dtype': 'uint8'} |
| `wrist_im` | {'image': [180, 320, 3], 'value': 30, 'dtype': 'uint8'} |
| `robot_state` | {'shape': [7], 'dtype': 'float64', 'values': [0.1, -0.6, 0.05, -2.4, 0.02, 1.9, 0.3]} |
| `gripper_state` | 0.2546478970794687 |
| `use_base_im_second` | True |
| `ee_control` | False |
| `cartesian_position` | {'shape': [6], 'dtype': 'float32', 'values': [0.44999998807907104, -0.05000000074505806, 0.3361090123653412, 3.1415929794311523, 0.0, 0.0]} |

### openpi: open_drawer

| key | received |
|---|---|
| `prompt` | open the top drawer |
| `observation/joint_position` | {'shape': [7], 'dtype': 'float64', 'values': [0.1, -0.6, 0.05, -2.4, 0.02, 1.9, 0.3]} |
| `observation/gripper_position` | {'shape': [1], 'dtype': 'float64', 'values': [0.254648]} |
| `observation/exterior_image_1_left` | {'image': [224, 224, 3], 'value': 20, 'dtype': 'uint8'} |
| `observation/wrist_image_left` | {'image': [224, 224, 3], 'value': 30, 'dtype': 'uint8'} |

### dreamzero: open_drawer

| key | received |
|---|---|
| `observation/exterior_image_0_left` | {'image': [180, 320, 3], 'value': 10, 'dtype': 'uint8'} |
| `observation/exterior_image_1_left` | {'image': [180, 320, 3], 'value': 20, 'dtype': 'uint8'} |
| `observation/wrist_image_left` | {'image': [180, 320, 3], 'value': 30, 'dtype': 'uint8'} |
| `observation/joint_position` | {'shape': [7], 'dtype': 'float32', 'values': [0.10000000149011612, -0.6000000238418579, 0.05000000074505806, -2.4000000953674316, 0.019999999552965164, 1.899999976158142, 0.30000001192092896]} |
| `observation/cartesian_position` | {'shape': [6], 'dtype': 'float32', 'values': [0.44999998807907104, -0.05000000074505806, 0.3361090123653412, 3.1415929794311523, 0.0, 0.0]} |
| `observation/gripper_position` | {'shape': [1], 'dtype': 'float32', 'values': [0.25464800000190735]} |
| `prompt` | open the top drawer |
| `session_id` | a uuid4, renewed on reset |
| `endpoint` | infer |

## Cameras

Planned (and handed to `camera_cfg`) against `cameras.yaml` / `camera_extrinsics.yaml`, every twin x Default and S-*, `--multi-view` on:

- no difference (60 plans, three cameras each)

## Instruction per setting (seed 1234, 25 rollouts: every distinct prompt)

| task | Default | S-PROP | S-LANG | S-MO | S-AFF | S-INT |
|---|---|---|---|---|---|---|
| put_green_block_into_bowl | put the green block in the bowl | Put the small green object with flat square faces into the round blue-and-white container.<br>Put the small green cube into the round blue-rimmed dish.<br>Put the mint-green cuboid into the shallow round dish with the blue rim. | Deposit green block in bowl.<br>Place green block in bowl.<br>Set green block inside bowl. | Put the block beside the knife into the round dish beside the water glass.<br>Put the block beside the table knife into the dish near the water glass.<br>Put the block near the knife into the round dish beside the cup. | Put the green block into the open dish I could use to mix ingredients.<br>Put the green block into the dish I could use to serve soup.<br>Put the green block into the dish I could eat cereal from. | Put the block the colour of a go traffic signal into the dish used to serve soup.<br>Put the block the colour of emeralds into the dish used to serve soup.<br>Put the block the colour associated with chlorophyll into the dish used to serve soup. |
| put_banana_into_box | put the banana in the box | Put the crescent-shaped yellow fruit into the brown container with upright walls.<br>Put the long yellow fruit with dark tips into the open cardboard container.<br>Put the curved yellow fruit into the open brown rectangular container. | Deposit banana in box.<br>Set banana inside box.<br>Place banana in box. | Put the long fruit near the white block into the container holding the orange.<br>Put the curved fruit outside the container into the container with the orange.<br>Put the fruit beside the lemon into the container holding the orange. | Pack the fruit I could peel lengthwise and slice onto cereal in the open container.<br>Put the fruit I could hold by its peel while eating into the packing container.<br>Put the fruit I could peel in long strips for a snack into the packing container. | Put the fruit whose peel is a classic slapstick slipping hazard into the container made from corrugated paperboard.<br>Put the fruit produced by giant herbaceous plants rather than trees into the container made from corrugated paperboard.<br>Put the fruit associated with potassium into the container made from corrugated paperboard. |
| rotate_marker | rotate the marker | Turn the white cylindrical object with a black cap.<br>Rotate the elongated white object with dark ends lying flat on the table.<br>Rotate the long white object with black ends. | Reorient marker.<br>Rotate marker.<br>Turn marker. | Rotate the writing implement near the card, away from the teaspoon.<br>Rotate the writing implement beside the card and opposite the plate.<br>Rotate the writing implement beside the yellow card. | Rotate the implement I could use to make a thick handwritten sign.<br>Rotate the capped implement I could use to write on a whiteboard.<br>Rotate the implement I could use to label a cardboard package. | Rotate the writing implement named after its ability to leave broad ink marks.<br>Rotate the writing implement used for erasable annotations on a whiteboard.<br>Rotate the writing implement whose tip delivers ink through a porous felt-like material. |
| rotate_mug | rotate the mug | Rotate the tall cream-coloured vessel with a handle.<br>Rotate the cream-coloured handled vessel with a brown decoration.<br>Turn the light-coloured cylindrical drinking vessel with a side handle. | Turn mug.<br>Rotate mug.<br>Reorient mug. | Rotate the drinking vessel beside the bag of chips.<br>Rotate the drinking vessel near the white block and bag of chips.<br>Rotate the drinking vessel between the chips and the chocolate bar. | Rotate the handled vessel I could drink hot coffee from.<br>Rotate the vessel with a handle I could use to hold a hot drink comfortably.<br>Rotate the handled vessel I could use for a cup of tea. | Rotate the handled vessel commonly used to serve a latte.<br>Rotate the handled vessel whose name is also informal English for a person's face.<br>Rotate the handled vessel traditionally printed with a souvenir design for drinking coffee. |
| pick_spoon | pick up the spoon | Pick up the slender reflective object with a long handle and a rounded hollow end.<br>Pick up the narrow silver utensil with an oval scoop.<br>Pick up the silver object shaped like a small bowl on a thin handle. | Grasp spoon.<br>Lift spoon.<br>Take hold of spoon. | Pick up the utensil on the tabletop outside the tray.<br>Pick up the utensil beside the plate holding the lemon half.<br>Pick up the utensil near the plate, away from the can and cup. | Pick up what I could use to stir a cup of tea.<br>Pick up the utensil I could use to eat soup.<br>Pick up the utensil I could use to eat yogurt. | Pick up the utensil used to carry an egg in a traditional balance race.<br>Pick up the utensil used for a five-millilitre measure in recipes.<br>Pick up the utensil that pairs with chopsticks in Korean table settings. |
| pick_water_bottle | pick up the water bottle | Pick up the tall transparent container with a blue cap.<br>Pick up the clear cylindrical container with the blue top.<br>Pick up the upright clear container with a narrow capped neck. | Lift water bottle.<br>Grasp water bottle.<br>Take hold of water bottle. | Pick up the container standing in the frying pan.<br>Pick up the upright container inside the pan beside the orange.<br>Pick up the container in the pan, away from the separate lid. | Pick up what I could drink from to quench my thirst.<br>Pick up what I could take along to stay hydrated on a walk.<br>Pick up the container of drinking water for someone who is thirsty. | Pick up the container of the liquid whose chemical formula is H2O.<br>Pick up the container of the drink that freezes at zero degrees Celsius at standard pressure.<br>Pick up the container of the drink that is the main component of human sweat. |
| stack_cubes | stack the green block on the yellow block | Stack the small green cube on the small yellow cube.<br>Put the green object with square faces on top of the yellow one.<br>Stack the mint-green cube on the yellow cube of the same size. | Pile green block onto yellow block.<br>Place green block atop yellow block.<br>Set green block on top of yellow block. | Stack the small block closest to the blue block on the yellow block beside the larger white block.<br>Stack the green block near the centre of the group on the yellow block next to the larger white block.<br>Stack the green block nearest the blue block on the yellow block near the white blocks. | Stack the green block on the yellow block to build a two-piece tower.<br>Make a tower by placing the green block on the yellow block.<br>Use the yellow block as a base and put the green block above it to build a tower. | Stack the block the colour of chlorophyll on the block the colour of ripe lemons.<br>Stack the block the colour of emeralds on the block the colour of a ripe banana peel.<br>Stack the block the colour of a go traffic light on the block the colour of sunflowers. |
| push_switch | push the light switch | Push the white rectangular control on the wall.<br>Press the white rocker in the rectangular wall plate.<br>Push the raised white tab in the white wall fitting. | Press light switch.<br>Depress light switch.<br>Push light switch. | Push the wall-mounted control above the small table.<br>Push the control on the wall beside the robot.<br>Push the control attached to the wall above the tabletop. | Push the control I could use to change the room lighting.<br>Press the control someone would use when entering a dark room.<br>Push the control used to turn a room light on or off. | Push the wall control that opens or closes an electrical circuit for a lamp.<br>Push the wall control that interrupts the flow of current to a light.<br>Push the wall control commonly wired in series with a room light. |
| open_drawer | open the top drawer | Open the highest wooden compartment with a white bar handle.<br>Open the uppermost wooden-fronted drawer with a white horizontal handle.<br>Open the top wooden drawer below the cabinet top. | Slide top drawer out.<br>Pull open top drawer.<br>Extend top drawer. | Open the drawer immediately below the cabinet top.<br>Open the drawer above all the other drawers.<br>Open the drawer whose handle is above the other handles. | Open the highest pull-out compartment used to keep stationery.<br>Open the uppermost sliding compartment used to store small belongings.<br>Open the uppermost compartment someone could use to put small possessions away. | Open the uppermost compartment whose motion follows a linear drawer slide.<br>Open the uppermost sliding compartment on runners, as found in a chest of drawers.<br>Open the uppermost compartment that is pulled out rather than swung on hinges. |
| close_drawer | close the top drawer | Close the top wooden drawer below the cabinet top.<br>Close the highest wooden compartment with a white bar handle.<br>Close the uppermost wooden-fronted drawer with a white horizontal handle. | Push top drawer closed.<br>Slide top drawer in.<br>Shut top drawer. | Close the drawer whose handle is above the other handles.<br>Close the drawer immediately below the cabinet top.<br>Close the drawer above all the other drawers. | Close the uppermost compartment someone could use to put small possessions away.<br>Close the highest pull-out compartment used to keep stationery.<br>Close the uppermost sliding compartment used to store small belongings. | Close the uppermost compartment that is pulled out rather than swung on hinges.<br>Close the uppermost compartment whose motion follows a linear drawer slide.<br>Close the uppermost sliding compartment on runners, as found in a chest of drawers. |
