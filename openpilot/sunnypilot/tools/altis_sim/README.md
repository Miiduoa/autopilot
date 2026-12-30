# altis_sim

Closed loop longitudinal simulation of a gasoline TSS2 Corolla / Corolla Altis (1.8 L, CVT), for trying a tune
before it goes in a car.

Everything that runs on the device is the real code: radard's lead Kalman filter, `LongitudinalPlanner`
(lead MPC and cruise law), `LongControl`, the car's speed Kalman filter and the Toyota `CarController` that
builds `ACC_CONTROL`. Only two things are simulated: the car behind `ACC_CONTROL` (`plant.py`) and the world,
which is a lead vehicle and the road grade (`scenarios.py`).

```
python -m openpilot.sunnypilot.tools.altis_sim.run                               # stock tune on the nominal car
python -m openpilot.sunnypilot.tools.altis_sim.run --config stock light_hold     # compare two tunes
python -m openpilot.sunnypilot.tools.altis_sim.run --plants all                  # also on slower/faster variants of the car
python -m openpilot.sunnypilot.tools.altis_sim.run --tag jam --per-scenario      # one group of situations, one line each
```

## The car model

`plant.py` is a gray box model of what sits behind `ACC_CONTROL`: Toyota's PCM, the engine and CVT, and the brake actuator.

```
u_d = ACCEL_CMD delayed
y   = first order lag of u_d            feed-forward part, engine or brake
c'  = kc * (u_d - a)                    the PCM's own closed loop, this is what rejects hills
a   = y + c - grade
```

It was fitted to 3.3 h of drives with openpilot longitudinal control active, from 24 cars with the 1.8 L gasoline
engine in the public [commaCarSegments](https://huggingface.co/datasets/commaai/commaCarSegments) dataset
(771 one minute segments, 12.9 h in total). What the data says and what it does not:

| | from the logs | in the model |
|---|---|---|
| lag from command to acceleration, engine | 0.29 s at 5-10 m/s, 0.21 s at 10-20 m/s, 0.18 s above | 0.24-0.27 s |
| the same for the brakes | 0.09-0.16 s | 0.08-0.13 s |
| gain, engine above 10 m/s | 0.73-0.80 | about 0.95, the model is more willing than the car |
| open loop replay error (RMS) | | 0.073 m/s² (0.26 m/s² if the car followed the command exactly) |
| positive command at standstill to wheels turning | 0.85-1.2 s, 6 launches | 1.0 s |
| what the camera's own `ACC_CONTROL` asks for to keep a stopped car stopped, while openpilot is in control and that message does not reach the PCM | -0.4 m/s², 8 cars, 2.8 min | |
| deceleration left at the moment of stopping | 0.3 m/s², 5 stops | 0.75 m/s², the model stops harder than the car |
| coasting drag, idle creep, engine power limit | not identified | assumed values |

The fit is not sharp: several combinations of lag and gain reproduce the logs about equally well. So a tune is
never judged on the nominal car alone. `run.py --plants all` repeats every situation on four more cars with the lags
scaled by 0.6-1.8, the PCM gain by 0.6-1.4 and the delay between 0.05 and 0.15 s, and a change only counts
if it holds on all five.

Not modelled: the driving model (the lead and cruise policies decide, the end to end policy is held out of the way),
lateral control, sensor dropouts, a lead that is detected late or lost, wet roads, and whatever the PCM does
when a stopped car is held on a steep grade.

## Situations

`scenarios.py` has 21 hand built situations that isolate one behaviour each (launch, set speed changes, hills, a lead that
brakes gently, hard, or to a stop, stop and go, a crawling jam, a stopped car ahead, cut-in, cut-out), and 46 real ones
where the lead replays the speed of a real Corolla recorded in traffic, on the grade measured by its accelerometer
(`data/`, 10 jam, 12 city, 8 road, 8 highway and 8 hilly drives of 56 s).

Two situations are beyond what ACC is allowed to brake (3.5 m/s²): a lead braking to a stop at 6 m/s², and stopped
traffic that only comes into view 85 m ahead at 80 km/h. They are reported separately with their impact speed.
A tune cannot prevent them, the car's own AEB is what acts there.

## Numbers

`metrics.py` computes everything from the simulated car's true motion.

| column | meaning |
|---|---|
| crash, impact | collisions and the closing speed at impact |
| minGap, minTTC, TTC<2 | smallest gap, smallest time to collision, number of situations where it dropped below 2 s |
| jerkRMS, jerkP99, jerkMax | jerk below 3 Hz while moving, m/s³ |
| g/b sw | switches between driving and braking per minute |
| aRev | reversals of the acceleration across ±0.15 m/s² per minute |
| vErr | RMS difference to the lead's speed while following |
| launch | time from the lead starting to roll until the car rolls |
| stopGap, jolt | gap when stopped behind a lead, deceleration left at the moment the car stops |
| restops | stops made while the lead was already moving again |

## Adding a tune

Add a `Config` in `run.py`. `cp` overrides `CarParams` fields, `patches` replaces module constants for the duration
of a run (`{"opendbc.car.toyota.carcontroller:ACCEL_WINDUP_LIMIT": 0.18}`), and flags of `CarParamsSP` have their own switch.
