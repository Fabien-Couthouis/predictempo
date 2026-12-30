# PredicTempo

<img src="docs/images/predictempo-demo.jpg" alt="drawing" height="420" style="text-align:center"/>
<br>

[EDF](https://www.edf.fr/)’s (French electricity provider) "[Tempo](https://particulier.edf.fr/fr/accueil/gestion-contrat/options/tempo/details.html)" contract offers variable electricity pricing based on the day’s color: 300 blue (cheap), 43 white (moderate), and 22 red (expensive) days per year, with red days occurring only during winter. While this helped reduce my electricity bill, EDF only reveals the next day’s color at 11 a.m., making it difficult to plan energy-intensive tasks (cooking, laundry, etc.) in advance.

PredicTempo predicts red days up to 5 days ahead using weather forecasts. I collected historical weather data from Météo‑France (2016–2024) and Tempo history from EDF, engineered features that capture conditions linked to red days, and trained a machine learning model for binary classification. The model was exported to ONNX and embedded in a React Native Android app so I can check predictions on my phone.

This project covers end-to-end machine learning: data collection, feature engineering, modeling, and mobile deployment: a practical tool to help schedule energy use and save on electricity bills.

## How It Works

PredicTempo aligns with the November 2026 RTE *Période de Pointe* rule using a 3-layer hybrid engine running locally on-device:

1. **Physical load model (ONNX)**: a `LightGBM` regressor predicts the daily peak residual load in MW (`J+1..J+5`) from hourly Open-Meteo forecasts (temperature, 100 m wind, thermal inertia), calendar features, and installed wind capacity.
2. **Deterministic RTE rules (Layer 0)**: applies official `J+1` colors, calendar exclusions (weekends, public holidays, Dec 24/31), annual/monthly red-day limits, the 5-consecutive-day cap, and end-of-month forced clearing.
3. **AR(1) Monte Carlo simulation (Layer 2)**: runs 1,000 correlated 5-day trajectories with calibrated horizon uncertainty $\sigma(1..5)$ and day-to-day correlation $\rho$, propagating the simulated red-day stock day by day to output `P(Red Day)`.

See [docs/modeling_and_probabilities.md](docs/modeling_and_probabilities.md) for the full technical breakdown (features, $\sigma(h)$ / $\rho$ calibration, AR(1) equations, and Monte Carlo engine).

## Installation

### Python Setup

1. **Install [uv](https://docs.astral.sh/uv/)** (if not already installed):

   ```bash
   # On Windows
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   
   # On macOS/Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Clone the repository**:
   ```bash
   git clone git@github.com:Fabien-Couthouis/predictempo.git
   cd predictempo
   ```

3. **Install the project and dependencies**:
   ```bash
   uv sync
   ```


That's it! `uv` automatically creates and manages the virtual environment for you. You can now run any Python related command with `uv run <command>` which will automatically use the project's virtual environment and dependencies.

Alternatively, you can activate the virtual environment to  run commands directly:

```bash
#  macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
``` 

Python code (notebooks) can be found in the [notebooks folder](notebooks).

### Data Pipeline

The V2 data pipeline replaces legacy Météo-France scraping with reproducible CLI modules using ODRÉ eCO2mix, Open-Meteo Historical Weather (`temperature_2m` and `wind_speed_100m`), `data.education.gouv.fr`, `api-couleur-tempo.fr`, and RTE 2026–2027 *Période de Pointe* / Tempo rules:

```bash
uv sync
uv run predictempo-build-dataset
uv run pytest -v
```

See [docs/data_pipeline_v2.md](docs/data_pipeline_v2.md) for all individual CLI commands, reference files, and caching details.

### React Native Setup

Follow the [officiel setup instructions](https://reactnative.dev/docs/set-up-your-environment) from ReactNative. 

Usage is described in the [app folder](predictempo-app/README.md).