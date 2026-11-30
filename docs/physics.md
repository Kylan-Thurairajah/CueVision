# Billiards physics milestone

Add a bounded, deterministic 2D simulator for direct pots. Start from the rectified table, estimated ball centers and a documented pocket and cushion profile. Preview the predicted cue-ball and object-ball paths beside the existing advice.

Use ghost-ball geometry to generate candidate aim points. Evaluate a limited set of speeds and nearby aim directions with swept ball contacts, rolling deceleration, cushion rebounds, and pocket capture. Reject scratches and unintended contacts. Keep geometric advice when detection quality or simulation limits make a result inconclusive.

Preserve the existing advice and overlay contracts. Add optional simulation metadata with an aim point, speed, trajectories and fallback reason. Make physics opt-in during calibration.

Test the model with synthetic layouts and analytical collision cases. Run equivalent geometry and physics benchmarks with candidate counts, fallbacks and timing. Recorded shots with known table geometry are needed to measure physical trajectory, pot and scratch agreement before enabling physics by default. Bank-shot recommendations, spin, and multi-shot planning come after calibration.
