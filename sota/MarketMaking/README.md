# Market making backtests

This is a standalone experiment from the EMADE VIP Crypto Team, Georgia Tech (2025). [eval.py](eval.py) uses `hftbacktest` to replay order book data and score a strategy. The active LLM-GE configuration targets Titanic.

## Run a strategy

Use a separate Python environment with the dependencies imported by the selected strategy, including NumPy and `hftbacktest`. The repository lockfile does not include `hftbacktest`. Supply a compatible `data/btcusdt_20200201.npz` or change `DATA_FILES` to point to your own inputs. Run from `sota/MarketMaking`.

```bash
python eval.py
python eval.py --model seeds.seedHOST
```

The default is `seeds.seedGLTP`. See [seeds](seeds/) for other examples. A variant such as `models/model_12345.py` can be evaluated with `python eval.py --model model_12345 --variant_dir models`. Provide a `Model()` with a `run(hbt, recorder)` method. See the [data exploration notebook](dataExploration/BTCUSDT_explore.ipynb) for background.

## Interpret the result

Check the input snapshot, tick and lot sizes, fees and initial balance in the evaluator before comparing runs. The default score combines normalized ROI (40%) and Sharpe ratio (60%). Per-run statistics and fitness are written under `trained/<gene_id>/expN/`. Seed modules share the ID `seed`. A repeat replaces the scalar in `results/<gene_id>_results.txt`.

The current [evolution runner](../../src/run_improved.py) looks for a CSV with one numeric value per configured objective. Integrating this experiment requires aligning the filename, objective count and optimization direction. See the [seed guide](../../docs/source/seed_algorithms.rst).

## Add a strategy

Create `seeds/seedMyStrategy.py` and implement the same entry point as the [GLTP seed](seeds/seedGLTP.py).

```python
class Model:
    def run(self, backtest, recorder):
        # Implement the strategy and record observations here.
        ...
```

Run `python eval.py --model seeds.seedMyStrategy`. If the import fails, check the module name and working directory. For a recorder overflow, check the capacity passed to `Recorder` in the evaluator against the number of observations.
