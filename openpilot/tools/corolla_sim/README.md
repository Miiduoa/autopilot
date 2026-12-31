# corolla_sim

Closed-loop simulation of the 1.8L gasoline Toyota Corolla / Corolla Altis (TSS 2.0, `TOYOTA_COROLLA_TSS2`).
It drives the real `LongitudinalPlanner`, `LongControl` and Toyota `CarController` against a model of the car
that was identified from recorded drives, on synthetic scenarios and on traffic and roads replayed from
real Corollas.

```bash
scons -j4 --minimal openpilot/common openpilot/cereal msgq_repo openpilot/selfdrive/controls/lib/longitudinal_mpc_lib
python openpilot/tools/corolla_sim/run.py           # everything, takes about 15 minutes on 4 cores
python openpilot/tools/corolla_sim/run.py --quick   # synthetic scenarios and a sample of the real ones
python openpilot/tools/corolla_sim/run.py --suite curve --variant baseline --json out.json
python tools/test_runner.py openpilot/tools/corolla_sim/tests
```

`--variant baseline` switches this fork's Corolla changes off again (`COROLLA_TUNE=0`), which is upstream
sunnypilot. The other variants are in `variants.py`.

## What is in it

| file | what |
|---|---|
| `plant.py` | longitudinal model of the car: PCM, engine, CVT and brakes from `ACCEL_CMD` to acceleration, and the measured steering limit |
| `long_sim.py` | following, braking, stop and go, cut-ins: 19 synthetic scenarios and 482 one-minute recordings of real radar leads (405 of them replay long enough to be scored) |
| `curve_sim.py` | speed through bends: 8 synthetic roads and 162 recorded ones |
| `variants.py` | code variants for A/B comparison |
| `run.py` | runs the suites and prints the scorecard |
| `data/` | the recorded leads and roads |

## Where the data comes from

Everything is derived from the public [commaCarSegments](https://huggingface.co/datasets/commaai/commaCarSegments)
dataset (MIT license), which holds CAN logs of openpilot users' drives. Of the `TOYOTA_COROLLA_TSS2` segments,
two groups of cars were used:

* `gas18`: 53 cars with the 1.8L gasoline engine and CVT (VIN positions 4-5 `EP`, 7-8 `AE`), the powertrain closest to the Altis 1.8
* `tw`: 7 cars built in Taiwan (VIN `RKL`), nearly all hybrids: same chassis and steering, Taiwanese roads

1033 one-minute segments were parsed. `data/real_leads.npy` holds the radar lead (distance, speed), the
recorded car's own speed and the road grade at 10 Hz. `data/real_curves.npy` holds road curvature
(yaw rate over speed) and the recorded speed every 2 m. No video, GPS or identifiers are included.

## The car model

Identified from 4.4 hours of openpilot-engaged driving of the `gas18` cars:

* brakes answer in about 0.2 s and give about 8% more deceleration than asked for
* the engine and CVT answer in 0.5 s at city speeds and about 1 s on the highway
* below 35 km/h a firm gas request surges to about 1.5 times the request
* acceleration is capped by what the engine can give at each speed
* the PCM cancels about 90% of road grade by itself, slowly
* from standstill the car needs about 0.5 s after a positive request before it moves

Replaying the recorded commands through the model and comparing with the recorded acceleration (337 chunks,
4.2 h) gives an RMS error of 0.090 m/s², against 0.121 m/s² for a car that does exactly what it is told.
At low speed on the gas it is 0.30 against 0.48.

Steering: the median lateral acceleration while the torque command was above 90% of its limit was
1.82 m/s² at 18 to 43 km/h, 1.87 m/s² at 43 to 72 km/h and 3.1 m/s² at 72 to 97 km/h. That is what the EPS can hold.
While engaged, the recorded cars sat at the torque limit 5 to 7 times an hour, for half a second at a time,
at a median of 35 km/h.

## What is scored

Longitudinal: crashes (gap under 0.4 m), lowest time to collision, seconds below 2 s to collision, seconds
following closer than 0.8 s, headway, jerk (RMS and seconds above 2.5 m/s³), hardest braking, delay
from the lead pulling away to the car moving, gap when stopped, distance covered against the recorded car.

The 0.4 m threshold is a conservative scoring convention. The simulator does not model impact physics.
Keep the first threshold event even in replays shorter than 200 samples, set minimum TTC to zero for the event
and discard subsequent motion. Shorter replays without an event are unscored. TTC exposure, close following
and headway exclude the first 3 s of settling, so early events can have zero exposure. Elapsed time, reference
distance and exposure use the intervals between samples. Rates with no elapsed time are undefined.

Curves: seconds in which the road asks for more lateral acceleration than the EPS holds, by how much,
hardest braking, jerk, and travel time against the recorded car.

## What it cannot tell you

* There is no camera and no driving model. Leads come from radar alone, lane keeping is not simulated, and
  nothing here says anything about how well the car sees.
* The curve suite assumes the worst: a model that knows the road exactly but never slows for a bend by itself.
  The real model does slow down, so the upstream numbers are an upper bound, not what you get on the road.
* A real replay ends early when the simulated car arrives much faster than the recorded one at a new lead,
  because the recording does not say what that would have looked like.
* The model is the median of 53 American-market cars. One particular car, its tyres, load and brakes differ.
* A tune that depends on the car model is judged by that same model. The steering limit is the exception:
  it is a direct measurement.

None of this replaces driving the car.
