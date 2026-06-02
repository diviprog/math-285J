# Data Directory

Place local raw data files here. CSV data is intentionally ignored by git because OptionMetrics exports are large and proprietary.

The default dry-run filenames are:

- `linuuavjvzqvzeap.csv`: OptionMetrics-style option chains with at least `date`, `exdate`, `strike_price`, `best_bid`, `best_offer`, and `impl_volatility`.
- `ktt2jj0a8kliafsk.csv`: SPX spot prices with at least `date` and `close`.

Generated dry-run outputs are written to `outputs/dry_run/` and are also ignored.

Use `src.data.data_loader.clean_options(options_path, spot_path=spot_path)` to
build the analysis-ready option-chain table. The cleaner parses dates, rescales
strikes, computes mid prices, DTE, spot moneyness, applies
quote-quality/moneyness/DTE filters, and removes duplicate contracts by keeping
the highest-volume row.
