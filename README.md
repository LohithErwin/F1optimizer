# F1 2026 Hybrid Energy Deployment Optimiser

A simple simulation that tests where an F1 car with a 2026-style power unit should spend its battery energy around a lap to be fastest.

## What it does

1. Downloads the fastest 2024 qualifying lap for Monza, Monaco and Silverstone from the free [TracingInsights](https://github.com/TracingInsights) archive.
2. Fits a simple car model to that lap.
3. Swaps in a 2026-style power unit: a 400 kW engine plus a 350 kW electric motor and a battery.
4. Compares two simple deployment rules against a numerically optimised deployment. Every strategy must end the lap with the same battery charge it started with.

If the download fails, the script uses a synthetic track instead, so it still runs.

## Requirements

- Python 3.9+
- numpy, scipy, matplotlib, requests

```
pip install numpy scipy matplotlib requests
```

## Usage

```
python main.py
```

The script prints the lap time of each strategy and the time gained by optimising. It saves one graph per track to `output/`, showing speed, battery level and deployment along the lap.

## Example results

| Track       | Optimised gain vs best rule |
|-------------|-----------------------------|
| Monza       | 0.138 s/lap                 |
| Monaco      | 0.246 s/lap                 |
| Silverstone | 0.151 s/lap                 |

## Notes

- This is a simplified model. Every parameter is an assumption set at the top of `main.py`.
- The lap data is unofficial and for personal or research use only.
