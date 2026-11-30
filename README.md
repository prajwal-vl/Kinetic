# Kinetic — Intelligence in Motion

Educational sports coaching prototype: camera → pretrained pose estimation → joint angles → temporal feature window → exercise, posture, phase and anomaly models → coaching feedback.

Custom models require labeled training data; no validated accuracy or VR integration is claimed.

Setup: `pip install -r requirements.txt`. Run `python kinetic.py webcam` for pose tracking. See `python kinetic.py train --help` for model training.
